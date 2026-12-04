# 17. 인지 (P1): 합성 센서 감사, 데이터셋, LiDAR 콘 검출기, 보정된 노이즈 모델

Formula Student의 Acceleration과 Skidpad를 대상으로, relay가 게임에서 만드는 합성 센서(카메라 RGB/깊이, 깊이에서 만든 LiDAR)를 실제 FS 차량 센서와 비교해 감사하고, 그 데이터로 LiDAR 콘 검출기를 만들어 GT와 비교했습니다. 측정한 오차로 `perception.py`의 검출 노이즈 모델(거리·방위별 표)과 relay 가상 콘 검출기 프리셋을 보정하는 도구를 만들었습니다.

게임에서 얻은 값(데이터셋, 적합한 표, 분류기, 보정 프리셋)은 저장소에 넣지 않고 `data/recordings/perception/`에 둡니다. 이 문서에는 지표만 적습니다.

## 1. 코드

| 모듈 | 내용 |
| --- | --- |
| `apps/laplab/perception_sim.py` | 장착/카메라 모델(relay 규약), `lidar_from_depth`(relay `depth_lidar.cpp`의 numpy 이식), `emulate_lidar`(현실적 LiDAR: 임의 빔 표, 거리 노이즈, 거리별 손실, 빔 발산·혼합 픽셀, 밝기 기반 intensity, 회전 스윕의 모션 왜곡), 합성 장면 렌더러(평지 + FS 콘 메쉬 치수) |
| `apps/laplab/perception_lidar.py` | LiDAR 콘 검출기: ROI → RANSAC 지면 평면 → 높이 필터 → 격자 연결 성분 군집 → 콘 형태 검사(반경, 꼭대기 높이, 센서 해상도로 계산한 기대 점 수) → 위치(보이는 반쪽 보정) → 큰/작은 콘 |
| `apps/laplab/perception_color.py` | 콘을 카메라로 투영해 자른 영상의 색 특징(띠별 색도·밝기, 채도 높은 화소의 색상 히스토그램) + softmax 회귀 |
| `apps/laplab/perception_data.py` | MCAP bag에서 동기화된 프레임 스트리밍(복사 없음), GT 자세 보간, 자동 라벨(콘별 거리·방위, 영상 박스, 깊이 영상과 비교한 보이는 비율, LiDAR 점 수) |
| `apps/laplab/perception_eval.py` | 검출-GT 매칭, 거리 구간별 정밀도/재현율/위치 오차, 오차 표 적합(`laplab-perc-table/1`), 표에서 검출을 뽑는 `TableNoise`, relay 프리셋 파라미터 적합 |
| `apps/laplab/perception_bench.py` | bag 위에서 센서 소스별 검출기 실행, 색 분류기 학습, 시각 오프셋 측정, 가상 검출기 평가, 표 적합, 지연 측정 CLI |
| `apps/laplab/perception_loop.py` | 오프라인 폐루프: 검출 → `ConeMapper` → `CourseEstimator` → GT 코스 대비 오차, 소스별 비교 |
| `apps/laplab/perception.py` | `PercNoise.table` / `table_scale`, `perc_noise("table:<file>[*k]")`: 적합한 표를 bench/DynEnv 인지 노이즈로 사용 |
| `apps/laplab/perception_check.py` | 배포 뒤 실시간 확인: 카메라 stamp 나이, config `camera_stamp`, LiDAR `time` 필드 (§9.1) |
| `apps/laplab/perception_tables/lidar_hoop64.json` | 코드에 넣은 노이즈 수준 `lidar`의 표(우리 검출기 지표, §9.3) |
| `bridge/core/depth_lidar.*`, `bridge/windows/ac_relay_node.cpp`, `ac_app/ac_autonomy_bridge/*.lua`, `bridge/presets/fsk_e_ucm2016.json` | relay 센서 수정(§9.1, 브랜치 `p1/relay-sensors`) |
| `tests/python/test_perception_p1.py` | 합성 점군/영상 테스트 |
| `tests/test_core.cpp`, `ros2/src/ac_relay/test/ros_relay_e2e_test.cpp` | relay 수정의 C++ 단위 테스트와 e2e(mock) 테스트 (같은 브랜치) |
| `apps/laplab/perception_cam.py` | 카메라 콘 검출기(CenterNet형 CNN, ONNX 계약 메타데이터, 거리별 평가, LiDAR+카메라 융합; §9.4) |
| `apps/laplab/lidar_deskew.py` | 20 Hz 회전 LiDAR(L20)의 자세 이력 deskew 노드: 오도메트리(+자이로) 버퍼, 열 시각별 SE(3) 보간, 마지막 열 기준 (§11) |
| `apps/laplab/lidar_shadow.py` | 콘 소스들을 GT와 실시간 비교(거리별 재현율·FP, 위치 오차, 마지막 열→콘 지연), `/ac/viz/lidar/gt_cones` (§11) |
| `bridge/config/foxglove-fsk-dashboard.json` | Foxglove 대시보드 레이아웃(탭: LiDAR, Vehicle; 이후 제어·판단 탭을 붙일 바탕, §11.5) |
| `tests/python/test_lidar20.py` | 회전 스윕 → deskew 노드 → 콘 노드 연쇄의 기능 테스트(Accel 20 m/s, Skidpad 원) |
| `bridge/common/depth_frame_tag.hpp` | 깊이 프레임 픽셀에 새긴 렌더 stamp(앱 셰이더가 쓰고 relay가 읽음)와 relay의 stamp 결정(`DepthStampTracker`) (§12) |

## 2. 합성 센서 감사 (실제 FS 하드웨어 대비)

비교 대상: 32/64/128빔 회전형 LiDAR(Ouster OS1/OS2, Hesai XT32, Velodyne VLP-16급), 글로벌 셔터 카메라. 영향은 콘 검출 기준입니다. 순서는 영향이 큰 것부터입니다.

| # | 차이 | 측정/근거 | 콘 검출 영향 | relay 수정 제안 |
| --- | --- | --- | --- | --- |
| 1 | **카메라·깊이·LiDAR 타임스탬프가 한 게임 프레임 늦음** | relay가 GPU 텍스처를 읽는 시점의 상태 프레임 stamp를 붙이지만 텍스처는 그 전 프레임에 렌더됨. 후프 LiDAR 검출과 GT를 stamp + dt로 맞춰 보면 dt = −1/60 s에서 위치 오차 중앙값 1.2 cm, dt = 0에서 22 cm(13~27 m/s) | 큼: 속도 × 16.7 ms만큼 전후 오차(27 m/s에서 45 cm). 매핑이 속도에 따라 번짐 | Lua가 슬롯마다 렌더 시각(sim µs)을 기록(`AcCameraStreamSlot`에 `capture_sim_us`), relay가 그 값으로 stamp. 그 전까지 소비자는 −1/60 s 보정(`perception_bench.T_OFFSET`) |
| 2 | **노즈 카메라/LiDAR가 차체 안쪽** | `C_NOSE_WIDE`/`L_NOSE`가 x = 1.62 m, z = 0.34 m인데 차 앞끝은 약 2.1 m. 녹화 프레임의 LiDAR 점 4056개 중 약 3250개가 4 m 안(자기 차 노즈·윙). 4 m 너머 콘은 대부분 가려짐 | 치명적: 노즈 LiDAR로는 콘을 거의 못 봄(§4) | 장착을 노즈 앞(x ≈ 2.15 m)이나 메인 후프(z ≈ 1.0 m)로 옮기고, GeometryShot에서 자기 차를 빼는 옵션. 실제 LiDAR처럼 self-mask(차체 상자) 필터도 둠 |
| 3 | **차량 프리셋 자동 전환 시 카메라/LiDAR 장착이 바뀌지 않음** | `auto_match_car_preset`이 `preset_`과 IMU/GNSS/가상 검출기는 바꾸지만 `setup_sensor_publishers()`를 다시 부르지 않음. ucm_2016(프리셋 노즈 1.68 m, 전방 0.50/1.04 m)에서 `/tf_static`과 렌더는 시작 프리셋(1.62 m, 0.48/1.02 m) 그대로 | 중간: tf와 렌더는 서로 일치하므로 검출은 맞지만, 프리셋 파일을 고쳐도 반영 안 됨 | 프리셋 전환 때 카메라/LiDAR 퍼블리셔를 다시 만들고 rig를 push, tf_static 재발행 |
| 4 | **LiDAR가 완벽한 점** | 거리 노이즈 0, 손실 0, intensity 없음, 다중 반사 없음, 빔 발산·혼합 픽셀 없음, 링 고도가 균일 | 큼: 검출기가 실제보다 낙관적. 지면 제거 임계값, 최소 점 수가 실제에서 다르게 동작 | 거리 노이즈 σ(r), 거리·입사각별 손실, 혼합 픽셀(깊이 경계에서 앞/뒤 사이 값), intensity(알베도/휘도), 모델별 고도 표를 relay 옵션으로. 프로토타입: `perception_sim.emulate_lidar` |
| 5 | **모션 왜곡 없음** | 한 스캔이 한 순간의 깊이 영상. 실제 10 Hz 회전형은 한 바퀴 100 ms 동안 차가 움직임(27 m/s에서 2.7 m) | 큼(고속 accel): 디스큐 없이는 콘이 스윕 방향으로 밀림 | 열(column)마다 시간 오프셋을 두고 자세를 보간, 점마다 `t` 필드 발행. 프로토타입: `emulate_lidar(twist=...)` |
| 6 | **시야가 카메라에 묶임** | LiDAR가 카메라 하나의 깊이에서 나와 110°(노즈)까지. 360° 없음 | 중간: skidpad에서 옆 원의 콘을 못 봄, 매핑 커버리지 감소 | 카메라 여러 대(큐브맵 4~6면)를 합쳐 360° 스윕 |
| 7 | **깊이 샘플링 양자화와 반 픽셀 오프셋** | 가장 가까운 픽셀의 깊이를 읽고 광선은 정확한 각도로 둠, `cx = w/2`. 합성 평지에서 지면이 평균 1.6 cm(640×360), 4 cm(320×180) 올라오고 10~15 m에서 p95 6~10 cm | 중간: 지면 제거 임계값(4~6 cm)과 겹쳐 먼 곳 오검출/누락 | 픽셀 중심 광선(또는 쌍선형 보간)과 `cx = w/2 − 0.5`(ROS camera_info 규약). 실제 카메라 보정값처럼 camera_info도 맞춤 |
| 8 | **LiDAR 해상도가 깊이 영상보다 고움** | 노즈: LiDAR 열 간격 0.34°, 깊이 픽셀 0.45°/px → 같은 픽셀을 두 번 샘플 | 작음: 점 수가 실제와 다르게 셈 | 깊이 해상도를 LiDAR 각해상도의 2배 이상으로 |
| 9 | **조명** | 게임 세션 시각을 따름. 녹화 시각이 해질녘이라 영상이 매우 어두움. relay/Lua에 시간·날씨 API 없음 | 큼(카메라 색 분류) | CSP 날씨/시각 제어를 sim 명령으로 추가하거나 세션 시작 시각 고정. 실제 카메라는 자동 노출/HDR |
| 10 | **카메라 모델이 이상적** | 왜곡·노이즈·블러·롤링 셔터·자동 노출 없음, 글로벌 셔터와 같음. 미리보기 JPEG는 10 Hz 목표에 8.4 Hz | 중간: 영상 검출기 일반화 | 렌즈 왜곡·노이즈·노출 모델을 셰이더나 후처리로. 실제 카메라는 보정해서 camera_info에 |
| 11 | **가상 콘 검출기(`/ac/sensing/cones`)의 모델 범위** | 거리 바이어스 없음, 오차가 방위와 무관, 오검출이 시야에 균일 | 중간 | 표 기반 모델 옵션(§7의 표를 그대로 읽는 `cone_detector.table`) |

실제 차에서 달라질 것: 차체 self-mask와 장착 캘리브레이션(외부 파라미터 오차), 노면 반사·먼지·비, 콘의 반사 스트라이프로 인한 intensity 패턴, LiDAR 프레임 내부 타임스탬프와 디스큐, 카메라 노출과 색 균형, 시간 동기화(PTP). 이 시뮬레이터에서는 1번(타임스탬프)과 5번(왜곡)을 먼저 고쳐야 숫자가 실제에 가까워집니다.

## 3. 데이터셋

녹화: `data/notes/p1/rec_session.py`(게임 락을 세션 내내 잡고, 실행마다 녹화기 시작 → frozen worktree의 `drive.py` → 녹화기 정지). 모든 bag은 MCAP + `zstd_fast`입니다.

- 주 bag(`rosbag2_py` 녹화기, 표식 파일로 정지): `/ac/lidar/L_NOSE/points`, `/ac/camera/C_NOSE_WIDE/{image_raw, depth/image_raw, camera_info}`, `/ac/camera/C_FRONT/{preview/image/compressed, camera_info}`, `/ac/ground_truth/{cones, ego/odom}`, `/ac/sensing/cones`, `/ac/debug/cone_detection_truth`, `/ac/vehicle/state`, `/ac/imu/data_raw`, `/ac/wheels/odometry`, `/tf_static`, `/ac/sensors/config`, `/ac/drive/state`.
- `<bag>_front`(솎음 녹화기 `rec_decim.py`): `/ac/camera/C_FRONT/{image_raw, depth/image_raw}`를 헤더 stamp 기준 10 Hz로 솎아 원시 바이트 그대로 기록(30 Hz 원본은 RGB 83 MB/s + 깊이 110 MB/s라 전부 저장할 수 없음). RGB와 깊이는 같은 stamp라 같은 프레임이 함께 남습니다.
- 녹화기 정지: 이 기계에서는 `ros2 bag record` 자식 프로세스에 Ctrl+C가 전달되지 않아(첫 시도에서 MCAP 요약이 없는 bag 하나가 남음, 파일 순서로는 읽힘) 표식 파일·부모 PID·시간 제한으로 멈추는 녹화기를 씁니다.
- 게임 FPS: 노즈 RGB+깊이+LiDAR + C_FRONT 미리보기, 여기에 C_FRONT 원본을 더해도 60.0 FPS(측정 `probe_fps.py`).

| 실행 | 코스 (`acl_proving_ground-all`) | 주행 | 길이 | 크기 |
| --- | --- | --- | --- | --- |
| skid_fast, fskid_fast | KSAE skidpad | trim set C, 최고 14.4 m/s | 28~30 s | 0.12 + 0.61 GB |
| skid_slow, fskid_slow | KSAE skidpad | a_lat 8, 최고 9.5 m/s | 35~39 s | 0.15 + 0.80 GB |
| accel_fast, faccel_fast | accel | path, 최고 27 m/s | 12~20 s | 0.08 + 0.26 GB |
| faccel_mid | accel | 최고 16 m/s | 13 s | 0.26 GB |
| accel_slow | accel | 최고 10 m/s (+정지 약 3분) | 235 s | 0.81 GB |

합계 3.3 GB(`data/recordings/perception/bags/`, `f*`가 C_FRONT 포함). 차량 ucm_2016, 게임 시각은 해질녘(시각·날씨를 바꾸는 API가 없어 조명 변화는 없음). FSK 트랙은 게임에서 트랙을 바꿔야 해서 이번에는 녹화하지 않았습니다.

자동 라벨(`perception_data.label_frame`): GT 콘(`/ac/ground_truth/cones`)을 GT 자세(odom 보간, stamp − 1/60 s)로 base_link에 옮겨, 카메라 박스(콘을 감싸는 원기둥의 투영), 보이는 비율(콘의 카메라 쪽 반면 35개 표본점을 깊이 영상과 비교: 다른 콘이나 자기 차에 가린 콘이 표시됨), LiDAR 점 수를 붙입니다. 장착과 내부 파라미터는 bag의 `/tf_static`과 `camera_info`에서 읽습니다(실제 파이프라인과 같은 경로).

## 4. LiDAR 콘 검출기와 지표

검출기(`LidarConeDetector`): ROI(x 0.5~45 m, |y| < 25 m, 자기 차 상자 제외) → RANSAC 지면 평면(가설을 한 번에 풀고 1500점 표본으로 채점, 인라이어로 최소제곱 재적합) → 지면 위 4~80 cm → 0.25 m 격자 8-연결 성분 → 형태 검사(반경 ≤ 0.28 m, 꼭대기 0.10~0.70 m, 점 수 ≥ 센서 각해상도로 계산한 기대 점 수의 25 %) → 위치 = 점 평균 + 보이는 반쪽 보정(π/4·ρ, 센서 반대쪽) → 꼭대기 0.42 m 이상이면 큰 콘. 회전형 LiDAR는 점마다 `t`가 있으면 오도메트리 twist로 디스큐합니다(`detect(pts, twist=...)`).

센서 소스(같은 bag, 같은 GT):

- `nose`: 녹화된 relay `L_NOSE` 점군(16링, 차체 안쪽 장착, §2-2).
- `hoop`: 후프 위치(base_link x 0.5 m, z 1.04 m)의 `C_FRONT` 깊이에서 relay 알고리즘(`lidar_from_depth`)으로 만든 32링 LiDAR. relay를 고쳤을 때의 상한.
- `hoop_real`: 같은 깊이에서 OS1-64급 모델(`emulate_lidar`: 64빔, 0.18°, 거리 σ 1.5 cm, 거리별 손실 2→35 %, 빔 발산·혼합 픽셀, 10 Hz 스윕 왜곡 + 오도메트리 디스큐(속도 2 %, 요레이트 0.01 rad/s 오차)). 실제 차에 가장 가까운 소스이고 보정 표의 기준입니다.

GT 매칭: 0.5 m 게이트, 시야 안 40 m까지, 카메라 stamp − 1/60 s(§2-1). 재현율은 모든 GT 기준, `recall_vis`는 깊이 영상으로 판정한 보이는 콘 기준.

| 소스 | bag | 재현율 (보이는 콘) | 정밀도 | 위치 오차 p50 / p95 |
| --- | --- | --- | --- | --- |
| nose | skid ×2, accel ×1 | 0.31 (0.64) | 0.997 | 2.6 / 10.0 cm |
| hoop | fskid ×2, faccel ×2 | 0.84 (0.84) | 0.998 | 1.2 / 4.2 cm |
| hoop_real | fskid ×2, faccel ×2 | 0.68 (0.69) | 0.972 | 1.6 / 5.6 cm |
| 가상 검출기 `/ac/sensing/cones` (ucm 프리셋) | 같은 4개 | 0.51 | 0.94 | 10.2 / 37.2 cm |

거리별(hoop_real, 804 프레임, GT 16609개):

| 거리 m | 0~4 | 4~8 | 8~12 | 12~16 | 16~20 | 20~25 | 25~30 | 30~40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 재현율 | 0.82 | 0.98 | 0.99 | 0.92 | 0.72 | 0.45 | 0.30 | 0.20 |
| 정밀도 | 1.00 | 1.00 | 0.98 | 0.96 | 0.97 | 0.95 | 0.92 | 0.94 |
| 거리 바이어스 cm | +0.2 | 0.0 | −0.2 | −0.4 | −0.7 | −0.6 | −1.0 | −0.7 |
| 거리 σ cm | 0.4 | 0.8 | 1.2 | 1.7 | 2.2 | 2.2 | 2.3 | 2.1 |
| 방위 σ ° | 0.05 | 0.05 | 0.05 | 0.07 | 0.08 | 0.08 | 0.07 | 0.06 |
| 위치 p95 cm | 1.3 | 1.9 | 3.4 | 4.6 | 5.9 | 7.0 | 7.9 | 8.2 |
| 색 정확도 | 0.98 | 0.99 | 0.98 | 0.94 | 0.91 | 0.85 | 0.83 | 0.82 |

- 0~4 m 재현율이 낮은 것은 수직 시야(−22.5°) 아래로 콘 꼭대기만 걸리기 때문입니다. 4~16 m가 FS 속도에서 쓰는 구간이고 여기서 재현율 0.92~0.99입니다. 16 m 너머에서는 64빔에서도 작은 콘(0.325 m)에 빔이 2~3개만 걸려 점 수 검사에서 떨어집니다.
- 디스큐 효과(hoop_real, fskid_fast): 디스큐 없이 위치 p50 15.9 cm, p95 42.9 cm, 재현율 0.63 → 디스큐 후 1.6 / 5.2 cm, 0.70. 회전 스윕의 왜곡은 디스큐가 없으면 가장 큰 오차원입니다.
- 오검출: 자기 차 상자가 x 2.2 m까지일 때 0~4 m 오검출이 프레임당 0.9개(전부 자기 차 프런트 윙 끝판) → 상자를 x 2.5 m, |y| 0.8 m로 넓혀 0. 실제 차에서도 차체 self-mask는 장착 캘리브레이션과 함께 정해야 합니다.
- nose는 노즈 장착 때문에 4 m 너머 대부분이 가려집니다(재현율 0.31, 보이는 콘 기준 0.64). 보이는 콘만 보면 검출기 자체는 동작합니다.
- 지연(검출기 + 색 분류, 스캔을 메모리에 올린 뒤 스캔마다 3회 중 최소, 다른 에이전트 작업과 CPU를 나눈 상태): hoop_real(평균 10572점) p50 25 ms, p95 41 ms, 이 중 검출기만 약 8 ms(ROI 2, 지면 3.4, 군집 0.3, 형태 검사 2.7 ms). nose(4051점) p50 11 ms, p95 17 ms. `run` 출력의 지연은 CPU 경합으로 부풀려져 있어 `latency` 명령 값을 씁니다.

## 5. 색 분류

카메라 `C_FRONT`(1280×720 RGB, 해질녘)에 LiDAR 검출을 투영해 박스를 자르고, 띠 6개의 색도·밝기와 채도 높은 화소의 색상 히스토그램 12칸을 특징으로 softmax 회귀(파랑/노랑/주황). 학습: fskid_fast + faccel_fast의 GT 매칭 검출 3213개(학습 정확도 0.9997). 보류 bag(학습에 안 쓴 fskid_slow, faccel_mid)의 hoop_real 검출 기준 정확도:

| 거리 m | 0~4 | 4~8 | 8~12 | 12~16 | 16~20 | 20~25 | 25~30 | 30~40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fskid_slow | 0.98 | 1.00 | 0.99 | 0.98 | 0.96 | 0.88 | 0.86 | 0.84 |
| faccel_mid | 1.00 | 1.00 | 0.98 | 0.95 | 0.88 | 0.85 | 0.82 | 0.76 |

확률 0.6 미만은 `unknown`(먼 거리 4~9 %). 먼 거리 오류는 콘이 수 픽셀이고 어두워서입니다. 같은 트랙·같은 조명에서 학습·평가했으므로 실제 차 정확도로 읽으면 안 됩니다(§8).

## 6. 오프라인 폐루프: 코스 적합 비교

`perception_loop.py`: 각 소스의 검출을 GT 자세로 `ConeMapper`에 넣고 `CourseEstimator`로 KSAE 코스를 적합해 GT 코스와 비교합니다. 자세가 GT라서 인지만의 영향입니다. static = 출발점에 서 있는 처음 1 s, survey = 출발부터 주행 끝까지. 값은 bag(과 시드 3개)의 |오차| 평균입니다. model 소스는 같은 자세 궤적에서 `ConeDetector`로 GT 콘을 뽑습니다.

Skidpad(fskid ×2, 원 중심 오차 / 안쪽 반경 / 바깥 반경, cm):

| 소스 | static | survey |
| --- | --- | --- |
| hoop_real (검출기) | 1.3 / 1.0 / 4.2 | 1.8 / 1.7 / 2.4 |
| hoop (검출기) | 1.9 / 1.7 / 1.7 | 0.7 / 0.4 / 0.4 |
| nose (검출기, skid ×2) | 2.5 / 템플릿 / 템플릿 | 1.0 / 1.6 / 1.3 |
| 가상 검출기 (ucm 프리셋) | 20.5 / 12.5 / 21.3 | 5.8 / 33.3 / 42.0 |
| model:mid | 3.2 / 9.6 / 9.5 | 0.9 / 8.0 / 9.1 |
| model:high | 1208(원을 잘못 고름) / 9.9 / 39.2 | 4.5 / 31.4 / 35.5 |
| model:table (보정 표, §7) | 1.2 / 1.9 / 1.9 | 0.3 / 0.4 / 0.7 |
| model:table×2 | 213(시드 1개가 원을 잘못 고름) / 5.7 / 11.7 | 0.2 / 0.7 / 1.2 |

Accel(faccel ×2, 방향 ° / 결승선 횡오차 cm / 반폭 cm):

| 소스 | static | survey |
| --- | --- | --- |
| hoop_real | 0.028 / 3.4 / 0.4 | 0.001 / 0.1 / 0.1 |
| hoop | 0.042 / 5.7 / 0.4 | 0.007 / 1.9 / 0.0 |
| 가상 검출기 | 0.056 / 7.6 / 0.3 | 0.013 / 0.6 / 0.3 |
| model:mid | 0.093 / 9.9 / 3.8 | 0.014 / 1.2 / 1.4 |
| model:high | 0.433 / 52.1 / 7.1 | 0.026 / 2.6 / 3.1 |
| model:table | 0.022 / 2.6 / 0.1 | 0.002 / 0.1 / 0.2 |

- 현재 가상 검출기와 `mid`/`high` 노이즈는 현실적인 64빔 LiDAR 파이프라인보다 위치 오차가 5~8배 크고(가상 p95 37 cm vs 5.6 cm), skidpad 반경 오차가 10~40 cm로 커집니다. 그 노이즈로 학습·튜닝한 정책은 실제보다 나쁜 인지를 가정합니다.
- 보정 표 모델은 static에서 검출기와 비슷하지만(skidpad 1.2 vs 1.3 cm 중심 오차) survey에서는 검출기보다 낙관적입니다(0.3 vs 1.8 cm). 표는 프레임마다 독립 노이즈를 뽑는데 실제 검출 오차는 시간 상관(같은 콘을 같은 방향에서 볼 때 같은 바이어스)이 있어서 평균으로 줄지 않습니다. 강건성 시험에는 `table:<file>*2` 정도를 권합니다(재현율·오검출도 함께 커짐).
- 콘이 적은 static skidpad에서 노이즈가 크면(`high`, `table×2` 시드 하나) 추정기가 엉뚱한 원을 고릅니다(중심 오차 12 m). 이것은 인지 노이즈가 아니라 `CourseEstimator`의 실패 모드이고, 출발 전 몇 초 더 보거나 출발 후 survey로 다시 맞추면 사라집니다.

## 7. 보정된 노이즈 모델

`perception_bench.py table`이 검출기 실행 결과(`run_*.npz`)에서 거리 8구간 × 방위 3구간(0~20°, 20~40°, 40~70°)의 표를 적합합니다(`laplab-perc-table/1`): 검출 확률(전체/보이는 콘), 거리 바이어스·σ, 방위 바이어스·σ, 색 오류율, 구간별 오검출 수. 표본이 적은 칸은 이웃 칸으로 채우고 σ에 하한(거리 1 cm, 방위 0.05°)을 둡니다.

사용:

```python
from perception import perc_noise, ConeDetector
cfg = perc_noise("table:data/recordings/perception/eval/table_hoop_real/perc_table.json")    # *2 로 키움
det = ConeDetector(cfg, cones, labels, rng)    # bench/DynEnv에서 기존 'mid' 자리에
```

relay 가상 검출기용으로는 같은 표에서 `cone_detector` 프리셋 키(`range_noise_pct`, `bearing_noise_deg`, `range_50pct_m`, `falloff_width_m`, `color_accuracy_at_max_range`, `false_positives_per_scan`, …)를 적합해 `cone_detector_fit.json`으로 씁니다. hoop_real 기준 적합 결과의 성격: 거리 노이즈는 거리의 약 0.2 %(하한 1 cm), 방위 노이즈 약 0.07°, 검출 50 % 거리 약 23 m(폭 5 m), 오검출 스캔당 약 0.4개, 최대 거리 색 정확도 약 0.76. relay 모델은 거리 바이어스(−0.4 ~ −1 cm)와 방위별 차이를 표현하지 못합니다. 적합한 표·프리셋·분류기는 게임에서 얻은 값이라 저장소에 넣지 않습니다(`data/recordings/perception/eval/table_hoop_real/`에 보정 프리셋 `fsk_e_ucm2016_p1cal.json`이 있음).

재현:

```
cd apps/laplab
python perception_bench.py run --source hoop_real --clf <eval>/colour_front.json --bags <bags> --out <eval>
python perception_bench.py table --runs <eval>/run_*_hoop_real.npz --out <eval>/table_hoop_real
python perception_loop.py --bags <bags> --runs-dir <eval> --sources run:hoop_real virtual model:mid model:table:<table> --out <eval>/loop.json
python perception_bench.py latency --source hoop_real --clf <eval>/colour_front.json --bags <bag>
```

## 8. 실제 차와 다를 것, 다음 단계(phase 2)

실제 차에서 숫자가 달라질 곳:

- LiDAR 모델(§4의 hoop_real)은 문헌 사양으로 만든 것이라 실제 센서의 손실·노이즈·intensity·다중 반사와 다릅니다. 실제 센서로 같은 표를 다시 적합해야 합니다(표 형식과 도구는 그대로 씀).
- 색 분류기는 한 트랙, 한 조명(해질녘), 한 콘 텍스처로 학습했습니다. 실제 카메라에서는 다시 학습해야 하고, 반사 스트라이프의 intensity(실제 LiDAR에서만 나옴)를 색 단서로 함께 쓰는 것이 좋습니다.
- 자세가 GT입니다. 실제 차의 위치 추정 오차와 외부 파라미터 오차(장착 yaw 0.5°면 20 m에서 17 cm)가 더해집니다.
- 시간 동기화: 시뮬레이터의 1프레임 지연(§2-1)처럼 실제 차에서도 센서-자세 시각 오프셋을 측정해야 합니다(`perception_bench.py offset`와 같은 방식).

다음 단계:

1. relay 수정(§2의 1~7번): 렌더 시각 stamp, 장착을 후프/노즈 앞으로 + 자기 차 제외, 프리셋 전환 시 rig 재구성, LiDAR 노이즈·손실·intensity·스윕 시간 필드, 픽셀 중심 광선. 1·2·5번이 가장 큼.
2. 360° 커버리지(큐브맵) 또는 측면 LiDAR: skidpad 옆 원의 콘.
3. 카메라 YOLO 검출기(자동 라벨 박스로 학습, ONNX 내보내기) + LiDAR-카메라 늦은 융합. 이번에는 시간이 부족해 하지 않았습니다.
4. 조명·트랙 다양화: 낮 시간 세션, FSK 트랙, 다른 콘 텍스처로 색 분류기와 표의 일반화 확인.
5. 시간 상관 노이즈를 표 모델에 추가(콘별 고정 바이어스 + 프레임 노이즈)해서 survey 결과도 검출기와 맞추기.
6. 실시간 노드: 검출기(약 8 ms) + 색(약 17 ms)을 ROS 2 노드로 감싸 `/ac/sensing/cones`와 같은 메시지로 발행.

## 9. Phase 2

### 9.1 relay 센서 수정 (§2의 1·2·3·5번)

relay·앱·C++ 쪽 변경은 브랜치 `p1/relay-sensors`에 있고 배포할 때 main에 합칩니다(앱 파일이 설치본과 같아야 하는 `test_csp_lua_app_installed_and_synced` 때문에, 설치 전에는 main에 둘 수 없음). 아래 Python 쪽(`time` 필드 읽기, `camera_stamp_offset`, `perception_check.py`)은 main에 있고 옛 relay에서도 그대로 동작합니다.

| 수정 | 내용 | 시험 |
| --- | --- | --- |
| 렌더 시각 stamp | 앱이 카메라를 렌더할 때 paused-sim 시각을 기록하고, 상태를 쓸 때 `AcCameraStreamSlot.capture_age_us`(이전 `reserved`, 같은 배치)에 "상태 시각 − 렌더 시각"을 씁니다. relay는 카메라·깊이·camera_info·LiDAR의 stamp를 `상태 stamp − capture_age_us`로 붙이고(`ac_core::capture_stamp_us`), `/ac/sensors/config`에 `"camera_stamp": "capture"`를 냅니다. 옛 앱은 0을 쓰므로 옛 동작 그대로이고, 옛 relay는 그 칸을 읽지 않습니다(어느 순서로 배포해도 됨). `perception_data.BagFrames.camera_stamp_offset`이 bag의 config를 보고 0 또는 −1/60 s를 고릅니다. | `test_core` capture stamp, e2e `RigFollowsAutoMatchedPreset`(config 키), 배포 뒤 `perception_check.py` |
| 스윕 점 시간 | LiDAR 설정 `scan_period_s`(> 0이면 회전 스윕): 점마다 `time`(stamp 뒤 초, float32, velodyne 규약, `point_step` 24)을 붙이고, 차의 twist(기준점 속도 + ω × 장착 위치, 장착 축으로 회전)로 그 시각에 센서가 보았을 자리로 옮깁니다(실제 스윕의 모션 왜곡; 소비자는 오도메트리로 디스큐, `LidarConeDetector.detect(twist=...)`). 0이면 시간 0, 왜곡 없음(옛 동작). | `test_core` 스윕 시간·왜곡·twist |
| 장착 변형 + 자기 차 마스크 | 프리셋 `sensors.mount_variants.<이름>`이 카메라/LiDAR 항목의 키를 덮어씁니다. relay 설정 `"sensor_mount_variant"`로 고릅니다(없거나 모르는 이름이면 기본 rig, 경고). `fsk_e_ucm2016`에 `nose_front`(노즈 카메라/LiDAR를 차 앞 x 2.15 m, z 0.30 m로, 32링)와 `hoop`(x 0.45 m, z 1.12 m, 6° 아래, 32링 −16~+4°, 100°)을 넣었습니다. 둘 다 `scan_period_s` 0.1과 `self_mask`(base_link 상자 안의 점 제거)를 켭니다. 이름(`C_NOSE_WIDE`, `lidar_nose_link`)은 그대로라 소비자 변경이 없습니다. | `test_core` 프리셋 변형·self mask |
| 프리셋 전환 시 rig 재구성 | 자동 전환 때 카메라/LiDAR 퍼블리셔를 다시 만들고 `/tf_static`과 rig(앱이 새 장착에서 렌더)를 다시 보냅니다. | e2e `RigFollowsAutoMatchedPreset`: mock 차 ucm_2016 + 설정 프리셋 m17c에서 `camera_C_NOSE_WIDE_link` x가 ucm 값(1.68)인지. 수정 전 relay로 돌리면 1.62로 실패 |

배포 순서는 보고서에 따로 적었습니다(빌드는 relay를 멈춘 뒤 `pixi run build`, 앱은 `scripts/install_ac_app.py`). 확인은 `pixi run python apps/laplab/perception_check.py`(카메라 stamp 나이가 한 프레임 이상, config `capture`, LiDAR `time` 필드)와 짧은 녹화 뒤 `perception_bench.py offset --source hoop`(최적 dt가 0으로 바뀌어야 함)입니다.

### 9.2 시간 상관과 유령 검출을 넣은 표 모델

§6에서 표 모델이 survey에서 낙관적이었던 이유를 찾았습니다.

- **위치 오차는 시간 상관이 거의 없습니다.** 평가 행에 GT 콘 id와 시각을 넣고(`FrameEval.add(gt_id=, t=)`) 같은 콘의 연속 관측으로 AR(1)을 적합했습니다(`fit_temporal`, 14093쌍): 정규화한 거리 잔차의 한 스텝(0.1 s) 상관 ρ = 0.05, 방위 0.04, 검출 지속성 κ = 0.08, 색 오류 지속성 0.24. 지연 2·5·10·20 스텝 상관도 0 근처입니다.
- **원인은 콘에 묶인 오검출(유령)이었습니다.** 검출기 결과를 GT 위치로 바꾸면 코스 오차가 0, 같은 크기의 독립 노이즈를 더해도 0.1~0.3 cm인데, 참 검출만 남기면 3.3 cm → 0.2 cm로 줄었습니다(fskid_fast). 오검출의 위치를 보니 가장 가까운 콘의 센서 광선 위(가로 중앙값 5 cm)에 있고 광선을 따라 중앙값 +1.0 m 뒤(10~90 %: −0.6~+2.1 m)에 있습니다(혼합 픽셀과 빔 퍼짐이 콘 뒤로 끌리는 점). 세계 좌표의 같은 자리에 반복해서 생기지는 않습니다. 지도에서는 콘 옆에 붙어 원 적합을 끌어당깁니다.
- 표에 `ghosts`(콘 거리 구간별 검출 콘당 유령 확률 2~4 %, 광선 방향 오프셋 분위수, 가로 σ 7 cm, 콘과 같은 색일 확률 0.88)와 `temporal`(위 ρ, κ)을 넣었습니다. 균일 오검출(`fp_per_frame`)은 유령을 뺀 나머지입니다. `TableNoise.draw(ids=...)`는 콘마다 상태를 들고 AR(1) 잔차, 지속 검출, 지속 색 오류(틀린 색이 이어짐)를 뽑고, 검출된 콘마다 유령을 만듭니다. `ConeDetector`가 콘 번호를 넘깁니다.

폐루프(§6과 같은 방식, skidpad survey, 시드 5개 × bag 2개):

| 소스 | 원 중심 오차 cm | 안쪽 반경 cm | 바깥 반경 cm |
| --- | --- | --- | --- |
| hoop_real 검출기 (bag 2개의 값) | 3.3, 0.3 | 2.8, 0.7 | 3.6, 1.2 |
| 이전 표 모델(독립, 유령 없음; 6회 평균 / 최대) | 0.3 / 0.3 | 0.4 / 0.7 | 0.7 / 0.8 |
| 새 표 모델 `lidar` (10회 중앙값 / 최대) | 1.8 / 5.4 | 1.9 / 49 | 3.1 / 12.3 |

새 모델은 검출기와 같은 범위에 있고 10번 중 2번은 유령이 안쪽 원에 붙어 반경이 40~50 cm 틀립니다(꼬리 위험). 낙관적이지 않은 쪽으로 맞췄습니다. accel은 두 모델 모두 결승선 횡오차 수 mm입니다.

### 9.3 코드에 넣은 노이즈 수준 `lidar`

`perc_noise("lidar")`(배율: `"lidar*2"`)는 `apps/laplab/perception_tables/lidar_hoop64.json`을 읽습니다. 이 표는 우리 검출기(후프 64빔 LiDAR 모델, 디스큐, 색 분류)를 KSAE skidpad 2회·accel 2회(9~27 m/s)에서 잰 지표만 담습니다(거리 8 × 방위 3 구간의 검출 확률·바이어스·σ·색 오류·오검출, `temporal`, `ghosts`). 게임 파일 값은 없습니다. `mid`/`high` 대신 쓰면 되고, 강건성 시험은 `lidar*2`를 권합니다(§6에서 `high`는 위치 오차가 5~8배 비관적이었음).

### 9.4 카메라 콘 검출기와 융합

`perception_cam.py`: C_FRONT 영상(1280×720을 2×2 평균으로 640×360, 아래를 채워 384×640)에서 콘 4종(파랑, 노랑, 주황, 큰 주황)을 찾는 작은 CenterNet형 CNN(인코더 5단 + 스킵 디코더, stride 4, 히트맵·크기·오프셋 머리, 1.1 M 파라미터)입니다. 라벨은 자동 라벨(`label_frame`의 GT 콘 상자, 보이는 비율 ≥ 0.3, 반해상도에서 높이 ≥ 3 px)이고, 학습은 fskid_fast + faccel_fast(352장, 7028상자, 증강: 확대 0.8~1.4, 좌우 반전, 밝기·대비·감마·색 이득·노이즈), 60에폭 GPU 47분입니다. ONNX에는 `contract = ac-cone-detector-cam`, `contract_version = 1`, 클래스, 입력 크기, 축소 방식, stride, 출력 이름, `score_thr`을 넣고 `CamDetector`가 다르면 `ContractError`로 거부합니다. 데이터셋과 모델은 `data/recordings/perception/cam/`에만 둡니다(게임 영상 파생). 학습은 게임 락이 잡히면 GPU에서 멈춥니다(`device="cpu"`는 허용).

보류 bag(fskid_slow + faccel_mid, 452장, 보이는 비율 ≥ 0.5인 GT 상자 9978개, IoU ≥ 0.3):

| 거리 m | 0–4 | 4–8 | 8–12 | 12–16 | 16–20 | 20–25 | 25–30 | 30–40 | 전체 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 재현율 | 1.00 | 1.00 | 0.99 | 0.87 | 0.84 | 0.78 | 0.82 | 0.35 | 0.84 |
| 정밀도 | 0.78 | 0.96 | 0.93 | 0.93 | 0.91 | 0.89 | 0.98 | 0.99 | 0.92 |
| 클래스 정확도 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.98 | 0.98 | 0.95 | 0.987 |

학습 bag(fskid_fast)은 재현율 0.87, 정밀도 0.92로 과적합은 작습니다. 지연(한 장, 부하 있는 기계): 전처리 15 ms(uint16 2×2 합), ONNX 실행 4.2 ms(CUDA EP; CPU EP 77~94 ms), 디코드 1.6 ms. 카메라를 relay에서 640×360으로 받으면 전처리는 거의 사라집니다.

융합(`fuse`, `fuse_run`): 위치는 LiDAR 검출 그대로, 색은 LiDAR 검출의 투영 상자와 겹치는(IoU ≥ 0.25) 카메라 상자의 클래스, 카메라 상자가 없으면 HSV 패치 분류기(`--clf`), 같은 광선(방위 1.5° 안, 거리 차 > 0.3 m) 위에서 카메라 상자를 다른 LiDAR 검출에 빼앗긴 검출은 유령으로 버립니다. hoop_real(§9.2의 LiDAR 검출기 + HSV 색)과 비교(fskid_fast는 카메라 학습 bag):

| bag | 소스 | 재현율(보임) | 정밀도 | 오검출/프레임 | 유령/프레임 | 색 정확도 | 색 틀림 | 색 모름 | 원 중심 오차 cm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fskid_slow | hoop_real | 0.696 | 0.974 | 0.46 | 0.28 | 0.960 | 0.024 | 0.017 | 0.27 |
| fskid_slow | 융합 + HSV 대체 | 0.678 | 0.982 | 0.31 | 0.18 | 0.988 | 0.011 | 0.001 | 0.22 |
| faccel_mid | hoop_real | 0.587 | 0.963 | 0.27 | 0.23 | 0.924 | 0.047 | 0.029 | (결승선 횡오차 0.06) |
| faccel_mid | 융합 + HSV 대체 | 0.585 | 0.974 | 0.19 | 0.15 | 0.960 | 0.027 | 0.013 | (0.02) |
| fskid_fast | hoop_real | 0.701 | 0.973 | 0.43 | 0.32 | 0.919 | 0.042 | 0.039 | 3.28 |
| fskid_fast | 융합 + HSV 대체 | 0.682 | 0.982 | 0.27 | 0.20 | 0.983 | 0.013 | 0.004 | 3.27 |

- 위치 오차는 같습니다(p50 1.5 cm, p95 5~6 cm; LiDAR 위치를 그대로 씀).
- 색은 카메라만 쓰면 틀린 색이 1 % 아래로 줄지만 카메라 상자가 없는 검출(먼 콘, 가려진 콘)이 9~20 % "모름"이 됩니다. HSV 대체를 넣으면 틀림·모름 모두 hoop_real보다 작습니다.
- 유령 거부는 유령의 약 35 %만 없앱니다(나머지는 카메라 상자가 아예 없는 먼 거리 또는 콘과 거리 차가 커서 상자가 겹치지 않음). 그래서 정밀도는 +0.8~1.1 %p, 재현율은 −0.2~1.8 %p(참 콘 일부가 버려짐)이고, fskid_fast의 코스 적합 오차(3.3 cm, 남은 유령이 원 적합을 끌어당김)는 그대로입니다. 지도 단계에서 같은 콘 뒤의 반복 관측을 묶는 쪽(또는 유령을 아는 원 적합)이 다음 할 일입니다.
- 지연: LiDAR 검출기 7 ms + 카메라 21 ms(전처리 15 + 실행 4 + 디코드 2, CUDA) + 융합 1 ms 미만. 일괄 평가 중의 지연 수치는 기계 부하(다른 작업)로 크게 흔들려 따로 잰 값을 적었습니다.

## 10. 인지를 루프에 넣은 주행 (P1, FS 종목)

### 10.1 지도 단계의 유령 처리 (`perception_map.py`)

콘-광선 유령(진짜 콘 뒤 같은 센서 광선 위, 중앙값 +1 m)은 매 프레임 다른 곳에 생기므로 지도에서는 진짜 콘 옆의 약한 군집이 되어 원·차로 적합을 끌어당깁니다(§9.4의 fskid_fast 3.3 cm). GT 없이 실시간으로 쓸 수 있는 두 단계를 넣었습니다.

- `shadow_filter`(한 스캔): 같은 광선(방위 차 ≤ 1.5° 또는 횡 거리 ≤ 0.15 m) 위에서 거리 차 0.25~3.5 m인 두 검출 중 먼 쪽을 버립니다.
- `GhostAwareMapper`(`ConeMapper` 확장): 검출마다 그 순간 같은 스캔의 더 가까운 검출이나 히트 5회 이상인 더 가까운 지도 콘의 광선 그림자 안에 있었는지 기록합니다. 그림자 안 검출은 지도에 더하지 않고, 그 검출이 붙었을 지도 콘의 "그림자 히트"로만 셉니다. 그림자 히트 비율이 0.5를 넘는 콘은 `cones()`에서 빠지고 `ghosts()`로 나옵니다.

`perception_loop.py --mapper plain|ghost`, `bench.py` 조건의 `"mapper": "ghost"`로 고릅니다. 결과(survey 프로토콜, 원 중심 / 안쪽 / 바깥 반지름 오차, cm; "오라클" = 검출 중 참 콘만 남긴 지도):

| 소스 | 매퍼 | fskid_fast | fskid_slow |
| --- | --- | --- | --- |
| hoop_real | plain | 3.28 / 2.83 / −3.64 | 0.27 / 0.68 / −1.16 |
| hoop_real | ghost | 0.23 / 0.84 / −0.85 | 0.27 / 0.48 / −0.96 |
| hoop_real | 오라클 | 0.23 / 0.73 / −0.92 | 0.31 / 0.70 / −1.12 |
| 융합 + HSV | plain | 3.27 / 2.83 / −3.61 | 0.22 / 0.64 / −1.22 |
| 융합 + HSV | ghost | 0.23 / 0.84 / −0.84 | 0.30 / 0.39 / −0.96 |

ghost 매퍼는 정지(static) 적합에는 영향이 없고 가속 결승선 횡오차는 같거나 조금 낫습니다. 표 모델(`lidar`, §9.2·9.3) + ghost 매퍼도 c 0.28/0.56, r_in 0.36/0.69, r_out 0.69/1.05 cm(p50/p90)로, 검출기 수준과 표 모델 수준이 이제 맞습니다.

### 10.2 실시간 콘 노드 (`perception_node.py`)

```
pixi run python apps/laplab/perception_node.py --source front \
    --cam-model data/recordings/perception/cam/m2/cone_cam.onnx \
    --clf data/recordings/perception/eval/colour_front.json [--topic /ac/perception/cones] [--hz 10]
```

- 소스 `front`: C_FRONT 깊이(+RGB)에서 os1_64 hoop LiDAR를 흉내 내고(§9.2 `emulate_lidar`) hoop_real 검출기 → 카메라 융합(모델이 있으면) → HSV 대체 색. relay 변경이 필요 없습니다(relay는 구독자가 있을 때만 깊이를 렌더).
- 소스 `lidar`: relay 점군(`/ac/lidar/<이름>/points`). 기본 rig는 노즈 16링이라 품질이 낮고, `sensor_mount_variant: "hoop"`(32링, sweep `time` 필드)에서 쓰는 것이 목적입니다.
- 출력: `ac_msgs/ConeArray`(base_link, stamp = 촬영 시각; 옛 relay처럼 한 프레임 늦게 찍힌 stamp는 `/ac/sensors/config`의 `camera_stamp == "capture"`가 아니면 1/60 s 당김), color = 클래스+1(큰 주황 4), 공분산 (0.015 + 0.002 r)². 통계는 `/ac/perception/stats`(String JSON)와 `--stats-out`.
- 최신 프레임만 처리(5 ms 타이머, `--hz` 상한)하므로 밀리면 쌓이지 않고 프레임을 건너뜁니다.

기본 토픽은 `/ac/perception/cones`입니다. `/ac/sensing/cones`는 프리셋의 `cone_detector.enabled`가 켜져 있으면(`fsk_e_ucm2016`은 켜짐) relay의 가상 검출기가 이미 쓰는 토픽이라 둘이 섞입니다. 이 노드를 `/ac/sensing/cones`(docs/16의 이름)로 옮기려면 §10.5의 배포 단계가 필요합니다.

부하(다른 에이전트의 학습·pytest가 돌던 이 PC)에서 잰 지연(ms, p50/p95):

| 상황 | 처리율 Hz | 처리 | 나이(촬영→발행 시작) | 에뮬 | 검출 | 카메라 | 융합 | 색 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bag 재생(fskid_fast, 실시간) | 9.76 | 41 / 53 | 83 / 133 | 6.8 / 8.1 | 4.7 / 7.4 | 25 / 35 | 1.5 / 3.2 | 0.7 / 3.1 |
| 라이브 게임 슬롯(약 10분, 6079 스캔) | 9.84 | 41 / 61 | 33 / 50 | 7.3 / 8.9 | 4.7 / 6.9 | 18 / 35 | 1.1 / 2.9 | 5.7 / 15 |

10 Hz(실제 회전 LiDAR 속도)를 따라갑니다. 처리 예산 100 ms에 p95 61 ms라 여유가 있습니다. bag 재생의 나이가 큰 것은 재생기 지터 때문입니다. 라이브의 "버림"은 30 Hz 카메라에서 10 Hz만 고르는 것입니다.

### 10.3 소비자: 라이브 코스 추정 (`perception_live.py`, `drive.py --perception`)

- `RosConeFeed`: ConeArray(base_link, 촬영 stamp)와 GT odom을 구독하고, `PoseHistory`로 촬영 시각의 자세를 보간해(yaw 감김 처리) 매퍼에 넣습니다. 자세가 아직 없으면 기다리고, 기록보다 오래된 스캔은 버립니다.
- `drive.py --env ros --perception "ros:<topic>[,protocol=online|static,look_s=2,refit_s=1,mapper=ghost|plain,min_conf=0]"`: 출발점에서 브레이크를 잡고 `look_s` 동안 지도를 만들고(`look`), `CourseEstimator`로 코스를 맞춘 뒤 주 드라이버가 추정 코스를 달립니다. 계시와 콘 접촉 판정은 GT 코스입니다. `online`이면 `OnlineRefit`이 `refit_s`마다 커진 지도로 코스를 다시 맞춰 경로를 바꿉니다.
- `LeaseKeeper` / `LiveRefit`: 재적합 한 번(추정 25 ms + 경로 25 ms + MPC `set_path` ~220 ms)이 relay의 명령 lease 200 ms를 넘어 첫 재적합에서 `disarmed:TIMEOUT`이 났습니다. 처음에는 재적합 동안 스레드가 마지막 명령을 50 ms마다 다시 보내게 했고, 지금은 재적합을 루프 밖에서 합니다(§10.6). `LeaseKeeper`는 루프 안 재적합(`bg=0`)의 대비책으로만 남았습니다. `look` 뒤 드라이버 생성 전에는 disarm합니다(재 arm은 에피소드 reset).
- 오프라인: `perception_live.py replay --bag <bag> [--run <npz>]`. ROS 수준 재생 시험은 `data/notes/p1/e33_ros_replay.py`(자체 재생기 `bagplay.py`; 이 PC의 `ros2 bag play`는 메시지 없이 종료 코드 1로 끝나고 rosbag2_py의 mcap open이 가끔 access violation으로 죽어서 재시도합니다).

bag을 노드 → 토픽 → `RosConeFeed` → ghost 매퍼로 재생한 결과(cm; accel은 결승선 횡오차):

| bag | 정지 2 s 지도 | 주행 끝 지도 | 스캔 | 지도 콘 / 유령 제외 |
| --- | --- | --- | --- | --- |
| fskid_fast | (정지 구간 짧음) | c 0.18, r_in 0.37, r_out −0.62 | 258 | 89 / 1 |
| fskid_slow | c 0.63, r_in 3.7, r_out −2.8 | c 0.19, r_in 0.46, r_out −0.65 | 363 | 84 / 5 |
| faccel_mid | 방향 0.014°, 결승 1.1 | 방향 0.001°, 결승 0.11 | 114 | 43 / 0 |

### 10.4 게임 슬롯: 인지를 루프에 넣은 Skidpad·Acceleration

ucm_2016, acl_proving_ground-all, 노드 `--source front`(카메라 m2 + HSV), `--perception ros:/ac/perception/cones,protocol=online,look_s=2,mapper=ghost`, 드라이버는 G1b와 같습니다(skidpad `g1b/skid_mpc.json` clothoid, accel `g1b/endu_mpc.json` tangent fc=on).

| 종목 | 입력 | 비용 | 랩 s | 콘 | 정지 지도 c / r_in (cm) | 끝 지도 c / r_in (cm) | 재적합 | 건너뛴 프레임 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| skidpad | GT | 19.114, 19.110 | 4.755 / 4.721 | 0 | — | — | — | 0 |
| skidpad | 인지 | 19.627 | 4.765 / 4.723 | 0 | 7.9 / 6.0 | 0.47 / 0.59 | 16 | 109 |
| skidpad | 인지 | 20.698 | 4.773 / 4.722 | 3 (+0.375) | 6.4 / 4.5 | 0.56 / 0.72 | 14 | 110 |
| skidpad | 인지 | 19.521 | 4.772 / 4.724 | 0 | 10.0 / 7.2 | 3.9 / 3.5 | 12 | 91 |
| accel | GT | 7.113 | 7.113 | 0 | — | — | — | 0 |
| accel | 인지 | 7.109, 7.111 | 7.109, 7.111 | 0 | 방향 0.02° | 결승 횡 0.1~0.4 cm | 7 | 0 |

- Acceleration은 인지 루프에서도 GT와 같습니다(직선, 정지 지도만으로 충분).
- Skidpad는 랩이 GT보다 10~20 ms 느리고 세 번 중 한 번 첫 바퀴에서 콘 3개를 쳤습니다. 정지 2 s 지도는 앞 카메라로 보이는 38개 콘뿐이라 원 중심이 6~10 cm 틀리고, 주행 중 재적합이 경로를 옮깁니다. 재적합마다 약 0.3 s 동안 명령이 멈춰(lease는 유지) 프레임 90~110개를 건너뜁니다.
- 다음 할 일: 재적합을 주행 루프 밖(스레드)에서 하고 경로는 다음 스텝에서 바꾸기, 재적합 사이 경로 변화 제한(첫 바퀴), 정지 지도를 더 오래 보거나 360° LiDAR(hoop 변형)로.

GT+노이즈(표 모델) 대조는 `bench.py`(동역학 모델 `ucm_2016_dyn_v2`, 시드 3):

| 조건 | skidpad 비용 | 콘 | 지도 c / r_path 오차 cm | accel 비용 | 결승 횡오차 cm |
| --- | --- | --- | --- | --- | --- |
| GT(nominal) | 19.660 | 0 | — | 7.164 | — |
| 표 `lidar` + plain | 19.677 | 0 | 0.7 / 1.1 | 7.164 | 1.0 |
| 표 `lidar` + ghost | 19.670 | 0 | 0.8 / 1.2 | 7.164 | 1.6 |
| 표 `lidar*2` + ghost | 19.683 | 0 | 2.6 / 0.7 | 7.164 | 3.3 |

오프라인(표 모델)에서는 인지 비용이 GT 대비 +0.01~0.02(skidpad), 0(accel)입니다. 게임의 skidpad 차이(+0.4~1.6, 콘 접촉 1회)가 더 큰 이유로 보이는 것: 오프라인 시뮬레이션은 재적합 계산을 기다려 주므로 재적합 중 명령이 약 0.3 s 멈추는 일(게임은 프레임 90~110개 건너뜀)이 없고, 게임의 정지 지도 오차(원 중심 6~10 cm)가 오프라인(1 cm 아래)보다 큽니다. 재적합 지연을 오프라인에도 넣어 재현하는 것도 다음 할 일입니다.

### 10.5 배포: 노드를 `/ac/sensing/cones`로 옮기려면 (relay 재시작 필요)

1. `bridge/presets/fsk_e_ucm2016.json`의 `cone_detector.enabled`를 `false`로(relay의 가상 검출기가 같은 토픽을 쓰지 않게).
2. (LiDAR 소스를 쓸 때) `bridge/config/bridge.local.json`에 `"sensor_mount_variant": "hoop"`.
3. relay 재시작 후 `perception_node.py --source front|lidar --topic /ac/sensing/cones ...`, 소비자는 `--perception ros:/ac/sensing/cones,...`.

1번 없이 `front` 소스로 지금처럼 `/ac/perception/cones`를 쓰면 relay 변경이 필요 없습니다.

### 10.6 Skidpad 인지 격차 줄이기

§10.4의 skidpad 격차(+0.4~1.6, 콘 접촉 1회)를 세 가지로 고쳤습니다. 옵션은 `--perception ros:<topic>,...,bg=1,max_step=0.03,static_frac=0.5`이고 모두 기본값입니다.

1. **루프 밖 재적합**(`LiveRefit(background=True)`, `PreparedPath`):
   - 제어 스레드가 act 사이에 드라이버(와 trim 같은 하위 드라이버)를 얕게 복사하고 속성을 스냅샷합니다.
   - 작업 스레드가 지도 스냅샷으로 코스 적합 → 변화 제한 → 경로 → 복사본의 `set_path`를 합니다.
   - 다음 act 시작에서 `set_path`가 바꾼 속성만 실제 드라이버에 옮기고(0.1 ms 이하), 투영 hint는 그 순간의 호 길이로 다시 맞춥니다.
   - MPC 코드는 바꾸지 않았습니다. 작업 시간은 GIL을 나눠 써서 560~780 ms로 늘었지만 루프는 멈추지 않습니다.
   - 오프라인(dyn_v2, MPC)에서 루프 안 재적합은 act 최대 325 ms(100 ms 넘는 스텝 7개), 루프 밖은 최대 31 ms(0개)였고 비용은 같았습니다(19.674 / 19.671).
2. **변화 제한**(`limit_course_change`): 재적합 한 번에 skidpad 기하(두 원 중심, 출발·결승점, 안쪽·바깥 반지름)가 이전 코스에서 `max_step` 3 cm보다 많이 움직이지 않습니다. 정적 코스에서 시작하고, 여러 번 재적합하며 따라갑니다. 게임에서는 에피소드마다 1회만 걸렸습니다(정지 지도가 이미 좋음).
3. **정지 지도**: 게임에서 출발점 정지 중 스캔을 7 s 기록해(`data/notes/p1/m3/look_trials.py`) 창을 비교했습니다.
   - 오차가 텔레포트 직후 과도 때문이 아니었습니다. 히트 3~5개짜리 가짜 군집(GT 콘에서 1~1.8 m; 진짜 콘은 14~17 히트)이 원 적합을 끌어 원 중심 4~13 cm, 안쪽 반지름이 최대 58 cm 틀렸습니다. look을 4 s로 늘리면 이런 군집이 더 쌓여 오히려 나빠졌습니다(p50 5.1 cm).
   - 정지 적합은 이제 스캔의 `static_frac`(0.5) 이상에서 보인 콘만 씁니다. 같은 기록에서 look 2 s의 원 중심 오차가 최대 5.1 → 1.4 cm(p50 1.2 cm)가 됐습니다.
   - hoop LiDAR(`sensor_mount_variant: "hoop"`, 수평 100°)는 C_FRONT(70°)보다 넓습니다. 하지만 오차의 원인이 시야가 아니라 가짜 군집이었고, 문턱만으로 정지 오차가 끝 지도 수준(0.5~0.7 cm) 가까이 왔으므로 쓰지 않습니다(relay 변경 없음).
   - bag들은 출발점에 0.4~0.5 s만 서 있어 look 길이 비교는 게임 기록으로 했습니다.

게임(ucm_2016, acl_proving_ground-all, G1b MPC, 노드 `--source front`):

| 입력 | 비용 | 랩 s | 콘 | 스텝 간격 최대 ms | 건너뛴 프레임 | 정지 지도 c / r_in cm | 끝 지도 c cm | 재적합 (제한) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GT | 19.103 | 4.751 / 4.717 | 0 | 17.7 | 0 | — | — | — |
| GT | 19.105 | 4.753 / 4.720 | 0 | 17.4 | 0 | — | — | — |
| 인지 | 19.147 | 4.757 / 4.723 | 0 | 33.7 | 37 | 1.0 / 0.7 | 0.53 | 14 (1) |
| 인지 | 19.175 | 4.756 / 4.727 | 0 | 33.5 | 32 | 1.0 / 1.3 | 0.58 | 14 (1) |
| 인지 | 19.158 | 4.761 / 4.724 | 0 | 33.6 | 39 | 1.0 / 1.2 | 0.70 | 16 (1) |
| (§10.4, 이전) 인지 | 19.52~20.70 | | 0~3 | 150~167 | 91~110 | 6.4~10.0 / 4.5~7.2 | 0.5~3.9 | 12~16 |

- 기준(콘 0, 시간 GT의 +1 % 안)을 만족합니다. 비용은 GT 평균 19.104 대비 +0.2~0.4 %입니다.
- 명령 사이 간격은 최대 한 프레임(33 ms)이고 lease 재전송은 0회입니다. 남은 건너뛴 프레임 30~40개는 작업 스레드와 GIL을 나눠 쓴 탓입니다.
- 노드: 9.84 Hz, 처리 46 / 66 ms(p50 / p95).


### 10.7 FS 풀스택 게임 확인 (실차 첫날 구성, 실제 센서만 빼고)

구성:
- 인지: 노드 `--source front`(카메라 m2 + HSV), `--perception ros:/ac/perception/cones,protocol=online,look_s=2,mapper=ghost`(bg=1, max_step=0.03, static_frac=0.5).
- 드라이버: A4 MPC에 `mpc_grip_bayes` 1, 틀린 사전 `mpc_grip0` 1.3, `mpc_grip_store` 1(줄마다 새 저장소 파일, `LAPLAB_GRIP_STORE`)을 켰습니다.
  - skidpad: `bridge/recordings/mpc/a4/skid_mpc_grip_hi_store.json`
  - accel: G1b `endu_mpc.json`에 같은 그립 키를 더함, tangent, fc=on
- 액추에이터: G1b의 EPS 가상 액추에이터 `act_profile=docs/profiles/fs_eps_example.json`.
- 비교: 같은 구성의 GT 코스 4회. 2026-12-04 03:48–03:56, 각 4회.

| 종목 | 입력 | 회차 1–4 비용 (s) | 콘 | DNF | 스텝 간격 최대 ms | 건너뛴 프레임 | MPC 폴백 | μ̂ (끝) | MPC 벽시계 p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| skidpad | 인지 | 19.455, 19.287, 19.286, 19.290 | 0 | 0 | 33.6–34.2 | 77–105 | 0–0.17 % | 1.060 → 1.065 | 34–41 |
| skidpad | GT | 19.446 (콘 1), 19.173, 19.176, 19.170 | 1 | 0 | 17.3–33.7 | 0–3 | 0 | 1.065 → 1.068 | 13–14 |
| accel | 인지 | 7.096, 7.094, 7.090, 7.092 | 0 | 0 | 33.3–33.9 | 7 | 0 | 1.3 (배울 횡 하중 없음) | 26–31 |
| accel | GT | 7.082, 7.089, 7.089, 7.089 | 0 | 0 | 16.7–18.1 | 0 | 0 | 1.3 | 11–12 |

- 모두 완주했고 DNF는 0, 콘은 인지 0개, GT 1개(1회차)입니다. 사전 1.3에서 출발해 skidpad 1회차에 μ̂ 1.06으로 확신하고(t_sure 1.8–2.6 s), 2회차부터 저장소에서 이어받아 바로 빠릅니다. A4 §13.7과 같은 양상입니다.
- 시간(2–4회차 평균):
  - skidpad: 인지 19.288 대 GT 19.173(+0.6 %). G1b MPC + EPS(그립 추정 없음) 19.25–19.27보다는 +0.1 % 느리고, GT 풀스택은 그보다 0.4 % 빠릅니다.
  - accel: 인지 7.092 대 GT 7.089(+0.04 %).
  - 1회차(탐색)는 둘 다 19.45입니다.
- 인지 쪽 차이의 원인은 재적합 작업 스레드가 GIL을 같이 써서 MPC 한 스텝의 벽시계 p99가 13 → 34–41 ms로 늘어난 것입니다. 그래서 한 프레임씩 건너뛰는 일이 77–105번 납니다. EPS·그립 추정이 없던 §10.6(32–39번, +0.2–0.4 %)보다 큽니다. 다음 손볼 곳은 재적합을 별도 프로세스로 옮기는 것입니다.
- 지도: 정지 지도 원 중심 0.95–1.36 cm, 주행 끝 0.37–0.48 cm입니다. 1회차만 4.1 cm인데, 변화 제한이 수렴 중일 때 멈췄습니다. 노드는 9.83 Hz, 처리 40 / 56 ms였습니다.

### 10.8 조명·노출 변화에 대한 강건성 (오프라인)

AC의 시뮬레이션 명령(`SimCommand`: 텔레포트, 리셋, 세션 재시작, 피트)에는 시간대나 해 각도가 없어서, 보류 데이터(fskid_slow + faccel_mid)의 C_FRONT 영상에 광도 변환을 걸었습니다(`data/notes/p1/m5/photo_robust.py`). 노출은 선형광 공간에서 곱했습니다. 조건:
- 어스름: 노출 ×0.35, 잡음 3
- 밤에 가까움: ×0.12, 잡음 6
- 과노출: ×2.5
- 저녁 해: 노출 ×0.8, 화이트밸런스 R 1.3 / G 1.05 / B 0.7
- 흐림: 대비 0.55, 화이트밸런스 R 0.9 / B 1.12
- 흐림 1.5 px + 잡음 8

| 조건 | 카메라 재현율 | 카메라 정밀도 | 카메라 클래스 정확도 | 융합 색 정확도 skid / accel | 융합 색 틀림 skid / accel | skidpad survey 원 중심 cm | accel 결승 횡오차 cm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 명목 | 0.842 | 0.922 | 0.987 | 0.988 / 0.960 | 0.011 / 0.027 | 0.30 | −0.01 |
| 어스름 ×0.35 | 0.785 | 0.868 | 0.986 | 0.950 / 0.890 | 0.042 / 0.089 | 0.29 | −0.01 |
| 밤 ×0.12 | 0.698 | 0.756 | 0.959 | 0.902 / 0.862 | 0.084 / 0.113 | 0.30 | −0.05 |
| 과노출 ×2.5 | 0.843 | 0.927 | 0.987 | 0.989 / 0.964 | 0.010 / 0.024 | 0.30 | −0.01 |
| 저녁 해(WB) | 0.837 | 0.918 | 0.988 | 0.968 / 0.890 | 0.032 / 0.110 | 0.29 | −0.01 |
| 흐림(대비) | 0.821 | 0.922 | 0.986 | 0.905 / 0.893 | 0.073 / 0.083 | 0.30 | −0.05 |
| 흐림+잡음 | 0.652 | 0.670 | 0.918 | 0.940 / 0.871 | 0.051 / 0.116 | 0.31 | −0.02 |

- 융합 파이프라인의 위치·재현율·정밀도(skid 0.678 / 0.982)와 코스 적합은 모든 조건에서 그대로입니다. 위치는 LiDAR가 정하고, skidpad·accel 적합은 기하만 씁니다. 조명 때문에 skidpad 적합 수준이 깨지는 조건은 없습니다.
- 카메라 검출기는 노출 부족(밤 재현율 0.70, 정밀도 0.76)과 흐림+잡음(0.65 / 0.67, 클래스 0.92)에 약합니다. 과노출, 화이트밸런스, 대비에는 거의 그대로입니다(클래스 정확도 0.986 이상).
- 프레임 단위 색 틀림은 최대 11 %(accel, 어스름·저녁 해·밤·흐림+잡음)입니다. 카메라 클래스 정확도가 그대로인 저녁 해·흐림에서도 융합 색이 떨어지는 것은, 카메라 상자가 없는 먼 콘을 칠하는 HSV 대체 분류기가 색상(hue) 이동에 약하기 때문입니다. 지도는 콘마다 여러 번 본 색을 다수결하므로 지도 색은 이보다 낫지만 재지 않았습니다.
- 무너진 조건(색 정확도 0.85 미만, 적합 실패)이 없어 재학습하지 않았습니다. 손볼 곳은 HSV 대체의 확률 문턱을 올려 모름으로 남기기, 카메라 학습 증강에 노출 ×0.1–0.4와 흐림+잡음 넓히기입니다(지금 증강은 밝기·감마·색 이득·잡음).

### 10.9 지도·코스 적합을 별도 노드로 (`perception_course.py`)

실차처럼 지도와 코스 추정을 제어기와 다른 프로세스에서 돌립니다. §10.7에서 남은 +0.6 %는 드라이버 프로세스 안의 재적합 작업 스레드가 GIL을 같이 써서 생긴 것이었습니다. 노드로 옮기면 구조상 그 경합이 없어집니다.

- 코스 노드 `perception_course.py --event skidpad:<트랙>:<채점>`:
  - 입력: `/ac/perception/cones`(ConeArray, base_link, 캡처 시각), GT odom(자기 위치), `/ac/perception/course_cmd`.
  - 하는 일: GhostAwareMapper로 지도를 쌓고, 정지 적합(`static_frac`)과 재적합(1 s마다, 한 번에 3 cm 변화 제한)을 합니다.
  - 출력: `/ac/perception/course`와 `/ac/perception/map`.
- 메시지(계약 v1, docs/16 §2; 처음에는 `std_msgs/String` JSON이었고 2026-12-04에 타입 메시지로 바꿈):
  - 코스: `ac_msgs/CourseEstimate`, RELIABLE + TRANSIENT_LOCAL. header(자세 시각), contract_version, episode, seq, phase(STATIC/ONLINE/FAILED), kind(SKIDPAD/ACCEL), reason, limited, pose0, track_id, skidpad(`SkidpadGeometry`: 원 중심 2개, 안·바깥 반지름, 출발·결승, 입구 반폭) 또는 accel(`AccelGeometry`), 맞춤 콘, 중심선·좌우 경계(1 m 간격, 소비자가 경로를 다시 만들지 않고도 볼 수 있게), fit_rms_m, fit_cones, map_cones, scans, fit_gate, diag_json(진단용 나머지).
  - 지도: ConeArray, odom 좌표, 2 Hz. confidence는 리셋 뒤 스캔 대비 관측 비율입니다.
  - 명령: `ac_msgs/CourseCommand` `{cmd: CMD_RESET, episode, header.stamp}`.
  - 옛 설치(메시지가 빌드되지 않은 ac_msgs)에서는 노드와 드라이버가 `--transport auto`로 JSON에 머뭅니다. 한 릴리스 뒤 JSON 경로를 지웁니다.
  - 콘 입력은 BEST_EFFORT로 구독합니다(relay의 `/ac/sensing/cones`가 best-effort라 RELIABLE 구독은 연결되지 않음).
- 절차: 드라이버가 출발점에 세우고 reset(관측 시각)을 보냅니다. 노드는 그 뒤 look_s(2 s) 동안 쌓은 스캔으로 정지 코스를 냅니다(seq 1). 그다음에는 재적합으로 코스 매개변수가 5 mm 이상 움직였을 때만 냅니다. 그래서 드라이버는 실제로 바뀐 경우에만 경로를 다시 만듭니다.
- 드라이버: `drive.py --perception "ros:/ac/perception/cones,protocol=online,remote=1"`.
  - `look_remote`: 출발점에서 브레이크를 잡고 이번 에피소드의 정지 코스를 기다립니다.
  - `RemoteRefit`(LiveRefit 하위 클래스): 더 새로운 seq가 오면, 작업 스레드에서 코스·경로를 만들고 드라이버 사본에 set_path(PreparedPath)를 합니다. 적용은 다음 act에서 합니다.
  - 남는 GIL 사용은 경로와 MPC 참조·프로파일 재구축(경합 없이 ~350 ms)뿐이고, 그것도 바뀐 코스가 올 때만 합니다. `hold_s`(기본 1 s) 동안은 출발 직후라 교체를 미룹니다.
  - 기존 in-process LiveRefit은 오프라인과 벤치용으로 그대로 둡니다(remote=0이 기본).
- bag 재생 연결 시험(`data/notes/p1/m6_ros_smoke.py`: bag → 콘 노드 → 코스 노드 → 수신):
  - fskid_slow: 발행 7번(정지 1 + 재적합 6, 작은 변화 12번 생략). 노드 적합 8–24 ms. 마지막 원 중심 0.24 cm, rms 0.8 cm.
  - faccel_mid: 발행 3번. 결승 횡오차 −0.18 cm.
- 게임 슬롯(Skidpad ×3, §10.7 풀스택: 콘 노드 + 코스 노드 + A4 MPC(그립 추정, 새 저장 파일) + EPS):

  | 구성 | 시간 | 최대 명령 간격 | 건너뛴 프레임 | MPC 벽시계 p99 |
  | --- | --- | --- | --- | --- |
  | §10.7 in-process (ep1–3) | 19.287 / 19.286 / 19.290 | 33.8–34.2 ms | 77–105 | 34–41 ms |
  | 노드 분리, hold 없음 | 19.489 / 19.369 / 19.408 | 33.4–33.5 ms | 33 / 53 / 60 | 28–36 ms |
  | 노드 분리, hold_s 1 | 19.274 / 19.314 / 19.334 | 33.6–33.9 ms | 57 / 93 / 149 | 33–42 ms |

  - 콘 0개, 재시도 0, 경로 교체 실패 0입니다. 지도 끝 원 중심 0.42–0.85 cm, 정지 0.93–1.26 cm입니다.
  - 코스 노드의 적합은 p50 10 ms, 최대 33 ms입니다. 코스 도착 지연은 p50 17 ms(한 스텝)입니다.
  - hold 없음: 드라이버를 만드는 동안 쌓인 payload가 첫 act에서 바로 교체 작업을 시작합니다. 그래서 출발 가속 중에 GIL이 겹쳐 처음 30 m에서 0.08 s를 잃었습니다. `hold_s`(기본 1 s)로 첫 교체를 출발 1 s 뒤로 미루자 §10.7과 같은 수준이 됐습니다(평균 19.307, ep0도 19.27).
  - 시간은 나아지지 않았습니다. 노드 분리로 적합은 빠졌지만, 드라이버 쪽 교체 작업이 경합 상태에서 670–880 ms 걸립니다. 경합이 없을 때 이 작업은 코스 30 ms, 경로 30 ms, MPC `set_path` 290 ms입니다(`_build_ref`와 `trim._profile`, A4 영역). 이 MPC `set_path` 290 ms가 교체 6–9번마다 제어 루프와 GIL을 나눕니다.
  - 남은 손볼 곳은 두 가지입니다. 하나는 MPC의 참조·프로파일 재구축을 벡터화하거나 캐시하는 것이고(A4), 다른 하나는 교체 횟수를 줄이는 것입니다(첫 바퀴 뒤 min_change를 1 cm로).

#### HSV 대체의 기권과 지도 색

- 콘 노드의 HSV 대체는 확률 0.8 미만이면 모름이 됩니다. 기본값은 `HSV_MIN_PROB`이고 `--hsv-min-prob`로 바꿀 수 있습니다(이전 0.6).
- 지도 색은 기존 다수결 그대로이고, 모름도 한 표로 셉니다.
- §10.8의 7개 조건에서 GhostAwareMapper 지도(survey)의 색을 GT와 견줬습니다(`data/notes/p1/m6/photo_map.py`). 지도 콘 수는 skid 83개, accel 40개입니다.

| 조건 | 지도 색 정확 skid / accel (0.6) | 지도 색 틀림 skid / accel (0.6) | 틀림 (0.8) | 모름 (0.8) |
| --- | --- | --- | --- | --- |
| 명목 | 0.988 / 1.000 | 0.012 / 0 | 0 / 0 | 0.012 / 0.025 |
| 어스름 ×0.35 | 0.916 / 0.950 | 0.084 / 0.050 | 0.084 / 0.025 | 0.024 / 0.025 |
| 밤 ×0.12 | 0.892 / 0.925 | 0.108 / 0.075 | 0.084 / 0.050 | 0.024 / 0.025 |
| 과노출 ×2.5 | 0.988 / 1.000 | 0.012 / 0 | 0 / 0 | 0.012 / 0 |
| 저녁 해(WB) | 0.916 / 1.000 | 0.084 / 0 | 0.072 / 0 | 0.012 / 0 |
| 흐림(대비) | 0.904 / 0.925 | 0.096 / 0.075 | 0.096 / 0.075 | 0 / 0 |
| 흐림+잡음 | 0.904 / 0.975 | 0.084 / 0.025 | 0.072 / 0.025 | 0.024 / 0 |

- 0.8 문턱으로 지도 색 틀림이 0–2.5 %p 줄고, 그만큼 모름이 됩니다. 정확도 손실은 명목에서도 accel 0.025뿐입니다.
- 모름을 표에서 빼는 다수결(모름은 다른 표가 없을 때만)도 재 봤는데 더 나빴습니다. 틀림이 0.6 문턱과 똑같았습니다. 남은 틀림은 대부분 확신 있게 틀린 표, 곧 카메라 클래스나 높은 확률의 HSV 표입니다. 문턱 0.9도 흐림(대비)을 빼면 이득이 없고 모름만 늘어납니다.
- 어둡거나 흐린 조건에서 skid 지도 색 틀림 7–11 %가 남습니다. 손볼 곳은 §10.8과 같이 카메라 학습 증강(노출 ×0.1–0.4, 흐림+잡음)입니다. 코스 적합은 기하만 쓰므로 영향이 없습니다.

## 11. 20 Hz 회전 LiDAR 주사 패턴과 deskew (L20)

지금까지의 relay LiDAR(L_NOSE)는 깊이 프레임 한 장을 한 순간의 점군으로 바꿨습니다. 실제 회전형 LiDAR는 열마다 찍힌 시각이 달라서, 달리는 차에서는 한 바퀴 안에서 점들이 서로 다른 자세로 찍힙니다. 그래서 그 패턴을 게임에서 재현하고, 실제 차와 같은 방식으로 deskew 해 봤습니다. docs/18 §3.2의 요구(점별 시각 + 오도메트리 deskew)를 게임에서 직접 확인하는 것이 목적입니다.

### 11.1 주사 모델 (relay `RotatingLidar`, `bridge/core/depth_lidar.*`)

| 항목 | 값 / 규약 |
| --- | --- |
| 회전 | 20 Hz, 한 바퀴 1024열, 열 시각 `t_col = t_rev + c·(50 ms/1024)`. 바퀴 시작은 stamp 시계에 위상 고정(k번째 바퀴 = k·50 ms) |
| 열 방향 | 0번 열은 뒤(방위 180°), 위에서 보아 시계 방향: `az = 180° − c·360°/1024` |
| 링 | 32개, 0° ~ −22.5° 균등(0.726° 간격; OS1-32 "below horizon" 배치급). 0번 링이 가장 아래 |
| 낸 구간 | 앞 ±90°(열 256..768, 513열), 바퀴 시작 뒤 12.5–37.5 ms. 뒤쪽 반은 카메라가 없어서 냅니다 |
| 출력 | `/ac/lidar/L20/points`(PointCloud2, `lidar20_link`, relay 배치 x y z range ring time), stamp = **바퀴 시작**, `time` = 점 시각 − stamp. 미리보기 `/ac/lidar/L20/preview/points` |
| 깊이원 | 같은 위치(후프 0.45, 0, 1.12 m)의 깊이 카메라 2대, yaw ±45°, 10° 아래, 640×248, 수직 시야 46.6°(수평 약 96°), 매 게임 프레임 렌더(`target_hz` 100). 광선마다 축 코사인이 가장 큰 카메라를 미리 골라 둠 |
| 열 채우기 | 각 열은 시각이 가장 가까운 깊이 프레임에서 뽑습니다(프레임 t_f가 `t < t_f + dt/2`인 열을 채움; dt는 프레임 간격 EMA). 남은 시차(t_col − t_cam, 최대 반 프레임)는 센서 twist로 1차 보정(`p − v·dt − (ω·dt)×p`) |
| 끊김 | 프레임 간격이 max(50 ms, 6·반 프레임)를 넘으면 그 바퀴를 버리고 다음 열부터 다시 시작 |
| 설정 | 프리셋 `fsk_e_ucm2016`의 장착 변형 `lidar20`(`sensor_mount_variant`): 카메라 C_L20_LEFT/RIGHT와 L20을 **추가**합니다(변형에 기본에 없는 이름이 있으면 새 센서). 기본 rig와 L_NOSE는 그대로라 기존 소비자는 바뀌지 않습니다. Lua 앱 변경 없음(카메라 슬롯 4개 안) |
| `/ac/sensors/config` | L20 항목에 `model: "rotating_columns"`, `columns_per_rev`, `az_min/max_deg`, `column0_az_deg: 180`, `rotation: "cw"`, `stamp: "revolution_start"`, `ring0: "lowest"`, `rings`, 고도 범위, `source_cameras` |

시험(`test_core` `test_rotating_lidar_sweep`): 20 m/s, 1.2 rad/s로 도는 차를 해석적 깊이(60 Hz, 흔들림, 프레임 1장 빠짐)로 그려 넣으면, 참 자세로 되돌린 벽 잔차 p95 1.8 cm, 한 순간으로 본 잔차 p50 15.6 cm입니다. 열 시각은 0.025열 안, stamp는 50 ms 배수입니다.

게임 프레임 비용(15 s 측정 × 2회, 기준선 → L20 구독): 59.9 fps 그대로, 프레임 시간 p50 16.7 ms, p99 19.2 → 19.3 ms. 25 ms를 넘는 프레임이 구간마다 3개 생겼고 212 ms 멈칫이 1회 있었습니다. L20은 20.0 Hz, 스캔당 15280점, 31링(맨 아래 링은 대부분 자기 차 마스크), 스캔당 깊이 프레임 2.5장입니다.

### 11.2 deskew 노드 (`lidar_deskew.py`)

```
pixi run python apps/laplab/lidar_deskew.py --lidar L20 --odom /ac/estimation/odom --imu /ac/imu/data_raw
```

- 오도메트리(기본 `/ac/estimation/odom`, `--odom /ac/ground_truth/ego/odom`도 가능)를 stamp 순 버퍼(`PoseBuffer`)에 쌓고, 열 시각마다 위치는 선형, 회전은 slerp로 보간합니다(odom에 roll/pitch가 있으면 SE(3)).
- `--imu`를 주면 회전은 자이로 적분(`GyroBuffer`, 사다리꼴)으로 바꿉니다(LIO 방식).
- 기준 시각은 **마지막 열**입니다. 모든 점을 그 시각의 `lidar20_link`로 옮기고 출력 stamp = 마지막 열 시각, `time` = 0입니다(`/ac/lidar/L20/deskewed`).
- 마지막 열을 덮는 odom이 올 때까지 최대 `--max-wait-ms` 60 ms 기다리고, 그래도 없으면 마지막 구간의 속도·각속도로 외삽합니다(통계 `extrapolated`). 대기열은 3스캔입니다.
- 통계: `/ac/viz/lidar/deskew_stats`(String JSON), `--stats-out`.
- 게임: deskew p50 6–10 ms(p95 8–19 ms), 대기 p50 3 ms(p95 14–28 ms). 외삽은 텔레포트 직후에만 생겼습니다(669스캔 중 5).

`perception_node.py`에는 `--cloud-topic`(deskew된 점군 구독), `--deskew twist|none`, `--markers`가 붙었습니다. config에 `columns_per_rev`가 있으면 검출기의 기대 점 수를 그 해상도(0.35° × 0.726°)로 계산합니다. `perception_lidar.deskew()`(상수 twist) API는 그대로 둡니다.

**BLAS 스레드:** numpy를 쓰는 ROS 노드 여러 개가 각자 CPU 코어 수만큼 BLAS 스레드를 띄우면 서로 경합해 검출이 2.8 s, 디코드가 376 ms까지 느려졌습니다(약 300배). `lidar_deskew.py`와 `perception_node.py`는 시작할 때 `OMP/OPENBLAS/MKL_NUM_THREADS=1`을 기본값으로 둡니다(이미 정해져 있으면 그대로). 이후 검출 p50은 7 ms입니다.

### 11.3 군집과 시각화

deskew된 점군에서 기존 검출기(RANSAC 지면 → 높이 필터 → 격자 군집 → 형태 검사)를 돌리고 `--markers`로 `/ac/viz/lidar/clusters`(MarkerArray, base_link)를 냅니다.

- 통과한 군집: 클래스 색 원기둥 + "id n=점수".
- 거부된 군집: 빨간 상자 + "이유 n=점수". 이유는 `radius`, `top`, `n_pts`이고, 가까운 것부터 최대 300개를 냅니다.
- 매 메시지 첫 마커는 DELETEALL입니다.
- GT 콘은 `lidar_shadow.py`가 `/ac/viz/lidar/gt_cones`(초록 원기둥, base_link)로 냅니다.

시각화 토픽은 모두 `/ac/viz/lidar/...` 아래에 있습니다.

### 11.4 Shadow 비교 (게임, ACL Proving Ground, 연결 전)

방법:
- 주행: Skidpad(trim 주행기, GT 코스) 1회 + Accel(path, v_max 30) 1회.
- 동시에 돌린 콘 소스 다섯 개를 `lidar_shadow.py live`가 GT와 맞춥니다(게이트 0.5 m, 방위 ±55°, 40 m 안).
  - deskew: 추정 odom + 자이로
  - deskew_gtpose: GT odom
  - twist: 상수 twist
  - raw: deskew 없음
  - virtual: 기존 `/ac/sensing/cones`
- 구간 정의: Accel 고속 = v > 12 m/s이고 |r| < 0.2. Skidpad 원 = |r| > 0.6.
- 지연은 sim 시계로 잽니다. 기준은 마지막 열 시각(virtual은 stamp)이고, 콘 메시지가 도착한 때까지입니다.

| 소스 | 전체 재현율 | FP/스캔 | 오차 p50 / p95 (cm) | Skidpad 원 재현율 / FP | Skidpad 원 오차 p50 | 지연 p50 / p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| deskew (추정 odom) | 0.674 | 0.37 | 3.9 / 43.7 | 0.689 / 0.88 | 6.2 | 48 / 81 |
| deskew (GT odom) | 0.672 | 0.38 | 3.5 / 43.6 | 0.689 / 0.95 | 5.3 | 45 / 63 |
| 상수 twist | 0.676 | 0.31 | 4.4 / 42.5 | 0.697 / 0.77 | 7.1 | 32 / 49 |
| deskew 없음 | 0.442 | 4.37 | 36.9 / 109.7 | 0.342 / 9.46 | 51.1 | 34 / 56 |
| virtual (`/ac/sensing/cones`) | 0.523 | 0.58 | 10.0 / 45.8 | 0.542 / 0.86 | 11.0 | 67 / 67 |

거리 구간 재현율(deskew, 전체):

| 0–4 m | 4–8 | 8–12 | 12–16 | 16–20 | 20–25 | 25–30 | 30–40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.75 | 0.99 | 0.99 | 0.88 | 0.71 | 0.44 | 0.28 | 0.13 |

같은 구간의 virtual 재현율은 0.96, 0.96, 0.92, 0.76, 0.41, 0.11, 0, 0입니다.

- **deskew는 필수입니다.** deskew를 하지 않으면 FP가 12배이고, Skidpad 원 오차는 50 cm, 재현율은 0.34입니다. 형태 검사가 번진 콘을 거부합니다.
- **deskew 방법 사이 차이는 작습니다.** 20 Hz 한 바퀴의 앞 반쪽은 25 ms라, 자세 이력·GT·상수 twist가 cm 단위로만 다릅니다. Skidpad 원에서는 자세 이력이 상수 twist보다 p50으로 1–2 cm 낫습니다. 오프라인에서도 차이는 같은 크기였습니다(Accel 20 m/s 2.2/6.9 cm, Skidpad 원 0.8–1.0/3.0 cm, 이상적 회전 센서).
- 상수 twist가 지연이 짧은 이유는 odom을 기다리지 않기 때문입니다(deskew 노드 단계가 없음).
- 0–4 m 재현율이 낮은 원인은 두 가지입니다. 수직 시야의 아래 끝(−22.5°)이 콘 꼭대기를 약 1.9 m 밖에서야 잡습니다. 그리고 ±90° 밖의 옆 콘은 내지 않습니다.
- **한 세션의 시각 편향(§12에서 원인을 찾고 고침).** 첫 shadow 세션에서 L20 계열 모든 소스(GT odom 포함)의 진행 방향 오차가 −14 ms × 속도였습니다. 콘이 실제보다 가까이 보였고, 그래서 Accel 고속 오차 p50이 20 cm입니다. virtual은 0이었습니다.
  - 같은 relay로 이어서 돌린 세 세션(연결 주행, L_NOSE 비교, 같은 노드 부하의 L_NOSE 비교)에서는 L20·L_NOSE 모두 0 ± 0.5 ms였습니다.
  - 의심하는 원인은 기존 GPU 읽기 경로입니다. relay가 `slot.frame_id`가 바뀐 것을 본 뒤 공유 텍스처 한 장을 읽는데, 읽기가 늦으면 다음 프레임의 렌더가 이미 덮어써서 내용은 새 프레임, stamp는 이전 프레임이 됩니다. 앞선 FPS 측정 중 212 ms 멈칫이 그 위상으로 바꿨을 수 있습니다.
  - 고치려면 Lua에서 이중 버퍼와 프레임 번호를 쓰거나, relay가 읽은 뒤 `frame_id`를 다시 보고 바뀌었으면 버려야 합니다. 재현 시험이 먼저입니다.

### 11.5 연결 주행과 권고

shadow 결과는 virtual과 비교해 재현율이 높고(0.67 대 0.52), FP가 적거나 같고, 오차가 작고(3.9 대 10 cm), 지연이 짧았습니다. 그래서 연결 주행을 1회 했습니다.

- 구성: `drive.py --perception ros:/ac/perception/lidar_cones,protocol=online,look_s=2,mapper=ghost`. 코스 추정의 콘 소스를 deskew된 L20 콘으로 바꾸고, 주행기는 trim(skid_C)입니다.
- 결과: Skidpad 정상 완주, 랩 4.707 / 4.742 s, 콘 접촉 0, 비용 18.96. 같은 주행기·GT 코스의 shadow 주행은 콘 5개(+1.25 s)로 20.01이었는데, 이 차이는 1회씩이라 우연 범위입니다.
- 연결 주행 중 shadow(Skidpad 원): deskew 재현율 0.68, FP 1.0, 오차 p50 3.4 cm, 지연 p50 37 ms. virtual은 재현율 0.53, FP 1.5, 오차 11.7 cm였습니다.

권고:
- **Skidpad에는 꽂아도 됩니다.** `perception_node.py --cloud-topic /ac/lidar/L20/deskewed --deskew none`을 `lidar_deskew.py` 뒤에 두면 됩니다.
- **Accel은 §11.4의 시각 편향을 고친 뒤 꽂았습니다(§12).**
- 실차 스택(`realcar_bringup.py --cones /ac/perception/cones`)에는 런처가 deskew 노드와 콘 노드를 앞에 두고 넣습니다(§12.4). 실차에서는 L20 대신 실제 센서 이름을 씁니다.

### 11.6 Foxglove 대시보드

레이아웃 `bridge/config/foxglove-fsk-dashboard.json`은 탭 하나에 묶여 있습니다.

| 탭 | 패널 |
| --- | --- |
| LiDAR | 3D raw(`/ac/lidar/L20/points`, `time`으로 색칠, GT 콘 마커), 3D deskewed(`/ac/lidar/L20/deskewed`, 높이로 색칠, `/ac/viz/lidar/clusters`, `/ac/viz/lidar/gt_cones`), 아래에 `/ac/viz/lidar/deskew_stats`와 `/ac/perception/stats` 원문 |
| Vehicle | 속도·요레이트 그래프(GT, 추정, 자이로) |

제어·판단 탭(Overview·Controller·Estimation)은 같은 `Tab!dashboard`에 붙었습니다. 탭 전체와 새 토픽은 docs/20에 있고, LiDAR 탭은 "Perception (LiDAR)"라는 이름으로 그대로 있습니다.

여는 법:
1. 런처(`pixi run launcher`) 상태 줄의 Foxglove **시작**으로 `foxglove_bridge`를 띄웁니다(이미 돌고 있으면 상태만 보임). 주소는 `ws://127.0.0.1:8765`이고, 설정은 `bridge/config/foxglove.yaml`입니다. **Foxglove에서 열기**가 그 주소로 Foxglove를 엽니다.
2. Foxglove에서 Open connection → Foxglove WebSocket → `ws://127.0.0.1:8765`로 연결합니다.
3. Layouts → Import from file로 위 JSON을 고릅니다.

`foxglove.yaml` 허용 목록에 `/ac/viz/.*`, `/ac/perception/.*`, `/ac/estimation/.*`을 더했습니다. 이 변경은 브리지를 다시 띄워야 적용됩니다.

점군은 0.4 MB 남짓이라 같은 PC의 노드끼리는 공유 메모리 전송으로 갑니다(UDP만 쓰면 best-effort 큰 메시지가 사라집니다).

### 11.7 다시 돌리기

```
# relay: 설정에 "sensor_mount_variant": "lidar20" (프리셋 fsk_e_ucm2016, auto-match 그대로)
pixi run python apps/laplab/localization.py node --package gnss --est-model <model.json> --wheel-cal <cal.json>
pixi run python apps/laplab/lidar_deskew.py --lidar L20 --imu /ac/imu/data_raw
pixi run python apps/laplab/perception_node.py --source lidar --lidar L20 --no-camera --cloud-topic /ac/lidar/L20/deskewed --deskew none --markers --topic /ac/perception/cones
pixi run python apps/laplab/lidar_shadow.py live --sources deskew=/ac/perception/cones,virtual=/ac/sensing/cones --out <rows.jsonl>
pixi run python apps/laplab/lidar_shadow.py summarize <rows.jsonl>
```

## 12. LiDAR 시각 편향의 원인과 수정, Accel 연결 (L3)

§11.4의 "첫 세션만 −14 ms × 속도" 편향을 재현하고 원인을 찾아 고친 뒤, L20 콘 입력을 Accel에도 연결했습니다.

### 12.1 원인: 동기화 없는 GPU 읽기

- Lua 앱은 깊이 카메라마다 공유 텍스처 한 장에 렌더합니다. relay는 상태(`AcStateShm`)에서 `frame_id`가 바뀐 것을 보고 그 텍스처를 복사해 읽습니다. 두 프로세스 사이에 GPU 동기화가 없습니다.
- 그래서 relay가 읽은 픽셀이 공표된 프레임이 아니라 **다음 렌더**(드물게 이전 렌더)일 수 있습니다. stamp는 공표된 프레임의 렌더 시각(`capture_age_us`)이라, 내용보다 한 프레임(16.7 ms) 이릅니다.
- 내용이 더 늦은 자세에서 찍혔으므로 콘이 그만큼 가까이 보입니다. 부호와 크기가 §11.4의 −14 ms와 맞습니다.
- 비율은 relay 폴링과 게임 프레임의 위상에 달려 세션마다 다릅니다. 이번 슬롯들에서 relay가 센 값:

| 세션 | 다음 렌더를 읽은 비율 (왼쪽 / 오른쪽 카메라) | 평균 (읽은 픽셀의 렌더 시각 − 공표 시각) |
| --- | --- | --- |
| 1 | 58% / 90% | +10.0 / +15.4 ms |
| 3 | 14% / 47% | +2.5 / +8.1 ms |

  예전 stamp라면 세션 1의 Accel(27 m/s) 콘은 27–42 cm 앞당겨 보였을 것입니다. 다른 날 편향이 0이었던 것은 위상이 "같은 프레임" 쪽이었기 때문입니다. 고정 지연이 아니라서 상수로 빼면 안 됩니다.

### 12.2 수정: 렌더 시각을 픽셀에 새김 (`bridge/common/depth_frame_tag.hpp`)

실제 LiDAR가 하드웨어 stamp를 점과 함께 보내듯, 렌더 시각이 픽셀과 함께 갑니다.

- **Lua 앱** (`DEPTH_LINEARIZE_SHADER`): 깊이 캔버스의 0행 0–3열과 마지막 행 끝 4열에 같은 태그를 씁니다. 태그는 magic, `frame_id mod 2^24`, 렌더 시각(paused-sim µs) 상·하위 두 조각입니다. 모두 2^24 아래의 정수라 float32로 정확하고, 모두 음수라 태그를 모르는 reader는 "반환 없음"으로 버립니다. 그래서 이전 relay와 호환됩니다.
- **relay** (`DepthStampTracker`): 태그를 읽고, 그 픽셀을 한 줄 안쪽 값으로 되돌린 뒤, stamp를 **읽은 픽셀의 렌더 시각**으로 정합니다. 깊이 영상, L_NOSE, L20 모두에 적용됩니다.
  - 두 태그가 다르면 복사가 렌더와 겹친 것(찢어짐)이라 버립니다.
  - 이미 쓴 렌더를 다시 읽으면(“다음 렌더”를 읽은 직후에 흔함) 버립니다.
  - 태그가 없으면(이전 앱) 상태의 `capture_age_us`를 씁니다.
  - 세는 값은 relay 로그 `depth <cam>: read = announced frame …, next …, previous …, repeats …, torn …`로 나옵니다.
- RGB 영상은 태그를 넣지 않았습니다. 같은 경쟁이 있으니 카메라 검출을 시각에 민감하게 쓸 때 다시 봐야 합니다.
- 반복 읽기를 버리므로 스캔당 깊이 프레임이 2.5장에서 약 1.8장으로 줄었습니다. 남은 시차(열 시각 − 렌더 시각)는 최대 53 ms이고, 기존 1차 twist 보정이 처리합니다.

시험(`test_core` `test_rotating_lidar_racy_readback_stamp`):
- 27 m/s로 벽을 향해 달립니다. relay의 읽기는 "공표 프레임 → 다음 렌더 15회 → 찢어진 복사 1회 → 이전 렌더"로 바뀝니다. 모든 깊이 프레임이 relay와 같은 `DepthStampTracker`와 `RotatingLidar`를 거칩니다.
- 참 자세로 되돌린 앞벽의 스캔별 진행 방향 오차(최악 스캔)는 다음과 같습니다.
  - 픽셀 stamp: 5.5 mm (기준 < 3 cm).
  - 공표 stamp: 0.48 m (기준 > 0.3 m, 한 프레임 이동 = 27 × 16.7 ms = 0.45 m).
- 찢어진 복사 1회와 반복 읽기도 정확히 걸러야 합니다.

### 12.3 Shadow 비교 (게임, ACL Proving Ground)

편향(직선, |r| < 0.2, 매칭된 콘의 종방향 오차 중앙값 ÷ 속도):

| 속도 (m/s) | 수정 전 (§11.4 첫 세션) | 수정 후 (세션 1, 추정 odom + 자이로 deskew) | 수정 후 (GT 자세 deskew) |
| --- | --- | --- | --- |
| 8–14 | −13.8 ms | +0.2 ms | +0.3 ms |
| 14–20 | −1.7 ms | +0.1 ms | +0.2 ms |
| 20–26 | −15.5 ms (−34 cm) | +0.1 ms (+0.3 cm) | +0.1 ms |
| 26–35 | — | +0.1 ms (+0.2 cm) | +0.1 ms |

세션 1의 relay는 다음 렌더를 58–90% 읽었습니다(§12.1). 그런데도 편향은 virtual 검출기(±0.5 ms)와 같은 수준입니다.

지표:
- 재현율, 스캔당 FP, 매칭 오차를 종(차량 x)·횡(차량 y)으로 나눈 p50 / p95, 마지막 열(virtual은 stamp)에서 콘 도착까지 지연.
- 구간 정의는 §11.4와 같습니다.

| 구간 · 소스 | 재현율 | FP/스캔 | 종 p50 / p95 (cm) | 횡 p50 / p95 (cm) | 지연 p50 / p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| Accel 고속, path 주행기 27 m/s까지 (세션 1) · L20 deskew | 0.62 | 0.00 | 1.1 / 4.4 | 1.0 / 5.4 | 61 / 96 |
| 같은 구간 · virtual | 0.45 | 0.59 | 7.6 / 35.7 | 3.2 / 13.0 | 67 / 67 |
| Accel 고속, 실차 스택 15 m/s까지 (세션 3, GT 자세 deskew) · L20 | 0.66 | 0.00 | 1.2 / 4.5 | 1.1 / 6.3 | 66 / 84 |
| 같은 구간 · virtual | 0.45 | 0.52 | 6.2 / 35.9 | 3.2 / 13.3 | 67 / 67 |
| Skidpad 원 (세션 3, 회귀 확인) · L20 | 0.75 | 0.02 | 1.3 / 5.9 | 1.6 / 6.8 | 62 / 87 |
| 같은 구간 · virtual | 0.54 | 0.81 | 7.7 / 30.7 | 5.0 / 22.5 | 67 / 67 |

- L20을 virtual과 비교하면 이렇습니다.
  - 재현율이 1.4배입니다.
  - FP는 거의 0입니다.
  - 종방향 오차는 p50이 1/6, p95가 1/8입니다.
  - 지연 p50은 비슷하고, p95는 20–30 ms 깁니다.
- Skidpad는 §11.4(재현율 0.69, FP 0.88)보다 나빠지지 않았습니다. FP는 크게 줄었습니다. 경쟁 읽기로 두 카메라 프레임의 시차가 틀려 생기던 번진 군집이 원인이었을 수 있지만, 확인하지는 않았습니다.
- 지연 p50이 §11.4의 48 ms보다 15 ms 깁니다. 반복 읽기를 버려서 열을 채울 프레임을 더 기다리는 몫과 슬롯 부하가 섞여 있습니다.

### 12.4 연결 결정과 실차 스택 주행

결정: **L20을 Accel 콘 입력으로도 고를 수 있게 둡니다.** 재현율, FP, 위치 오차가 모두 virtual보다 낫고, 편향이 사라졌습니다.

런처 "콘 입력"의 LiDAR L20은 이미 두 종목에 같은 노드 구성(`lidar_deskew.py` → `perception_node.py`)을 띄웁니다. 바꾼 것은 두 가지입니다.
- **콘 토픽:** 런처가 L20 콘을 `/ac/perception/cones`(계약의 스택 인지 토픽)로 냅니다. 이전 `/ac/perception/lidar_cones`는 계약에 없어서 `realcar_bringup`의 그래프 검사가 실패로 판정했습니다.
- **course 명령 매칭 대기** (`perception_live.RosCourseClient.send`): 3 s에서 30 s로 늘렸습니다.
  - 실차 스택은 course 노드(below-normal)와 주행기를 함께 띄웁니다. L20 처리가 도는 게임에서는 course 노드가 뜨는 데 15–17 s가 걸렸습니다(LiDAR 없을 때 5.5 s).
  - 3 s만 기다린 reset 명령은 6회 모두 유실됐고, 주행은 출발 전 `no_course`로 끝났습니다.

실차 스택 주행 (`realcar_bringup --game acl_proving_ground-all --mission acceleration|skidpad --cones /ac/perception/cones`, GT 자세, 판정 `judge.py --runs 1`):

| 주행 | 판정 기록 | 콘 | 정지 | 비고 |
| --- | --- | --- | --- | --- |
| Accel 1 | DNF (출발 전) | — | — | 첫 정적 코스가 reset 뒤 10.3 s에 나옴(주행기 한도 8 s). relay 시작 직후 첫 주행이라 콘 스캔이 적었음(첫 적합 `skipped_small`) |
| Accel 2 | 6.258 s | 0 | 정지, 차선 안 | 10/20/40/60 m 1.58 / 2.52 / 3.94 / 5.26 s, 결승 15.0 m/s(스택 속도 한도) |
| Skidpad | 9.990 s (R2 4.858 + L2 5.006 + 콘 1 × 0.125) | 1 | 출구 구역 안, 마지막 콘 0.79 m 뒤 | 정적 코스 오차: 원 중심 3–4 cm, 반경 2–4 cm |

- 실차 스택의 Accel은 15 m/s에서 멈추는 설정이라, 27 m/s 연결 주행은 하지 않았습니다. 고속 지표는 path 주행기 shadow(위 표)에서 왔습니다.
- `realcar_bringup` 판정이 FAIL로 찍힌 이유는 위의 계약 토픽뿐입니다(이후 수정). AS 순서(OFF→CHECK→READY→DRIVING→FINISHED)는 통과했습니다.

남은 것:
- 첫 주행의 정적 코스 지연(8 s 한도)은 아직 남아 있습니다.
- relay 시작 직후 `judge.py`와 course 노드가 각각 한 번씩 rclpy `take_message`의 "Unable to convert call argument" 오류로 죽었습니다. 재현 조건은 모릅니다.

### 12.5 다시 돌리기

```
# relay: 이 브랜치로 빌드, 설정에 "sensor_mount_variant": "lidar20"; Lua 앱 설치(scripts/install_ac_app.py)
# 런처: 콘 입력 "LiDAR L20", 종목 Acceleration 또는 Skidpad, 실차 스택
# relay 로그의 depth <cam>: ... 줄: 다음 렌더를 읽은 비율과 버린 반복·찢어진 읽기
pixi run python apps/laplab/lidar_shadow.py live --sources deskew=/ac/perception/cones,virtual=/ac/sensing/cones --out <rows.jsonl>
```
