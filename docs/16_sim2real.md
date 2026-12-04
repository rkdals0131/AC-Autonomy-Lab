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

## 2. 실차가 내야 할 ROS 인터페이스 (모든 도구 재사용 조건)

도구(bagdata → dynfit/realcar, actuator ident, campaign, gapeval, drive.py, 추정기, MPC, 정책)는 아래 토픽 이름과 메시지 형식만 봅니다. 실차 쪽 `car_bridge` 노드(CAN·INS·인버터 → ROS)가 같은 이름·형식으로 내면 코드 변경 없이 씁니다. 실차에서 측정할 수 없는 특권 채널은 **NaN**으로 채웁니다(realcar 모드는 NaN을 쓰면 바로 실패하도록 되어 있음).

| 토픽 | 형식 | 실차 출처 | 쓰는 곳 |
|---|---|---|---|
| `/ac/ground_truth/ego/odom` | `nav_msgs/Odometry` | GNSS/INS 융합 자세·속도(base_link). bag 프레임 시계(이 토픽 기준으로 정렬) | bagdata(프레임 축), dynfit, gapeval 궤적 |
| `/ac/vehicle/state` | `ac_msgs/VehicleState` | `steering_deg_applied`(조향 엔코더), `throttle_applied`·`brake_applied`(인버터 토크 요청/최대, 브레이크 압력/최대), `acceleration_base_mps2`·`angular_velocity_base_radps`(IMU, base_link로 옮김), `velocity_base_mps`(INS), `drivetrain_torque_nm`(인버터 추정 토크), `gear`=1, `paused`=false | bagdata, realcar fit, 추정기 |
| `/ac/wheels/state` | `ac_msgs/WheelState` | `angular_velocity_radps`(휠 속도 센서 4개), `steering_angle_rad`(엔코더 + 조향 지도로 바퀴별). `load_n`, `slip_*`, `fx/fy/mz`, `surface_grip`, `suspension_travel_m`(댐퍼 포텐셔미터가 있으면 채움)은 NaN | bagdata, realcar fit, actuator ident |
| `/ac/imu/data_raw` | `sensor_msgs/Imu` | IMU 원시값(장착점) | 추정기(docs/07) |
| `/ac/gnss/fix`, `/ac/gnss/vel` | `NavSatFix`, `TwistWithCovarianceStamped` | RTK GNSS | 추정기, 맵 정렬 |
| `/ac/sensing/cones` | `ac_msgs/ConeArray` | 실제 콘 검출기(카메라+LiDAR, P1) 출력. stamp = 촬영 시각 | SLAM/코스 맞춤, 정책 관측 |
| `/ac/camera/<name>/image_raw`, `/ac/lidar/<name>/points` | `Image`, `PointCloud2` | 실제 센서 (이름은 사양의 sensors와 같게) | P1 인식, 기록 |
| `/ac/drive/command` | `ac_msgs/DriveCommand` | 우리 제어기 출력(정규화 조향·스로틀·브레이크) → car_bridge가 EPS·인버터·브레이크 명령으로 | 모든 드라이버, bag 명령 열 |
| `/ac/drive/control`, `/ac/drive/state` | `DriveControl.srv`, `DriveState` | 단일 소유권, arm/epoch, 워치독 200 ms, RES/사람 개입 해제(docs/01 §5와 같은 의미) | ros_env, campaign, bagdata(`armed`, `epoch`) |
| `/tf_static` | | 사양의 장착 위치(`vehicle_spec.sensor_fragment`) | 모두 |

- 시간: 모든 stamp는 하나의 시계(PTP 또는 차량 컴퓨터 시계). 센서 stamp는 측정 시각, 명령은 발행 시각. `latency.py`와 같은 방식으로 명령 → 바퀴각 응답 지연을 잽니다.
- 녹화: MCAP + zstd_fast(기존 녹화기 설정 그대로).
- 주행 기록: drive.py/campaign이 실차에서도 `trials.jsonl`·`runs.jsonl`·`traj/`를 쓰므로 `gapeval.py --sessions <실차 세션> --maneuver-session <실차 sysid 세션>`이 그대로 돕니다.

## 3. AC에서 옮겨지는 것과 아닌 것

| 항목 | AC에서 옮겨짐 | 옮겨지지 않음 → 실차에서 | 어떻게 덮나 |
|---|---|---|---|
| 차량 동역학 구조 | DynEnv 구조(이중 궤도, 하중 이동, 결합 슬립, 지연·컴플라이언스), 식별 파이프라인, 한계표 보정 | 수치 전부 | 사양 → 사전 모델(docs/15) → 실차 식별 → 사후 모델 |
| 타이어 | 형식(마찰 타원, 하중 감도 지수) | 마찰 수준: AC 식별값은 파일값보다 25–30 % 낮았음(온도·공기압, docs/12 §5). 실차는 노면·온도·마모로 세션마다 변함 | 사양의 `surface_mu_scale` 넓게, 세션 시작마다 원선회 한계 확인, 온라인 그립 추정(MPC A2) |
| 속도 그립(`mu_y_v2`) | 없음 | AC 타이어 가열의 대리 변수 | 실차에서 0으로 시작, 큰 원 데이터가 있으면 다시 맞춤 |
| 액추에이터 | 없음(AC 조향·페달은 이상적) | EPS 지연·변화율·백래시, 인버터 토크 응답, 브레이크 유압 | `actuator.py` 프로파일(docs/14): 게임 앞에 가상으로 넣어 개발, 실차 ident로 교체 |
| 지연 | 측정 방법(docs/07 §7) | AC 1 프레임 + relay. 실차: 센서 + 계산 + CAN + 액추에이터 | 실차에서 `latency` 방식 재측정, DR에 +0–2 프레임 |
| 상태 추정 | 추정기 구조, 잡음 모델 | GT 없음: INS 오차, 휠 슬립 | realcar 잡음 모델(realcar.NOISE)을 실측 산포로 교체 |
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
