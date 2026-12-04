# 20. Foxglove 대시보드: 센서·인지·제어기 내부 상태를 한 화면에

Foxglove 하나로 라이다, 군집된 객체, 차량 상태, 경로, 조향 명령, 스로틀·브레이크, 제어기와 판단 모듈의 내부 상태를 봅니다. 웹 UI를 따로 만들지 않고, 런처(`pixi run launcher`)는 요약만 보여 줍니다. 레이아웃 파일은 하나입니다: [bridge/config/foxglove-fsk-dashboard.json](../bridge/config/foxglove-fsk-dashboard.json).

## 1. 여는 법

1. 런처 상태 줄의 **Foxglove → 시작**으로 `foxglove_bridge`를 띄웁니다. 설정은 [bridge/config/foxglove.yaml](../bridge/config/foxglove.yaml)이고, 주소는 `ws://127.0.0.1:8765`입니다. 브리지가 이미 돌고 있으면 런처는 상태만 보여 줍니다.
2. **Foxglove에서 열기**를 누르면 그 주소로 Foxglove가 열립니다. 직접 열 때는 Open connection → Foxglove WebSocket → `ws://127.0.0.1:8765`를 고릅니다.
3. Layouts → Import from file로 `bridge/config/foxglove-fsk-dashboard.json`을 고릅니다. 처음 한 번만 하면 Foxglove가 레이아웃을 기억합니다.

조건:
- 제어기 내부 상태(`ac_msgs/DriveDebug`)는 그 메시지가 들어 있는 ROS 빌드가 필요합니다(`pixi run build`). 옛 빌드에서는 `drive.py`가 경고 한 줄을 내고 debug 토픽만 끕니다. 계획·참조 경로는 그대로 나옵니다.
- `foxglove.yaml` 허용 목록에 없는 토픽은 브리지가 내보내지 않습니다. 대시보드가 쓰는 토픽은 모두 들어 있습니다(`/ac/viz`, `/ac/drive`, `/ac/as`, `/ac/event`, `/ac/perception`, `/ac/estimation`, `/ac/lidar`, `/ac/ground_truth` 등).

## 2. 탭

| 탭 | 패널 |
| --- | --- |
| Overview | 3D(차를 따라감, 위에서 비스듬히): 참조 경로(파랑), MPC 예측 경로(초록), 인지 콘 지도(색별 원기둥, 불투명도 = 신뢰도), GT 콘, LiDAR 군집, GT 자세(흰 화살표)와 위치추정 자세(분홍 화살표). 그래프: 속도(GT vx, 제어기 vx, v_ref), 조향 명령(`/ac/drive/command`와 실제 실행 값), 스로틀·브레이크. 상태 전이: AS 상태, 판정 단계, 주행기가 본 코스 단계, 제어기 모드. 판정 노드의 랩·공식 기록·정지 판정(원문) |
| Controller | 그립 사후분포 평균·표준편차와 쓰는 그립, slack(앞 노드 / 전체 최대), solve·act() 시간과 최근 600 프레임 solve p99, fallback·status·QP 반복과 fallback 비율, 트랙션 컨트롤(최대 슬립, 절단 요청, 적용, 스로틀), 앞바퀴 슬립각(현재 / 프레임 끝 예측), 모드와 fallback 이유, 누적 통계 |
| Estimation | vx·vy·요레이트: GT, 위치추정 노드(`/ac/estimation/odom`), 주행기 내부 추정기. 위치추정 오차(같은 stamp의 GT 대비 위치, 진행·횡 방향, 요각) |
| Perception (LiDAR) | L2의 LiDAR 탭 그대로(docs/17 §11.6): raw·deskew 점군, 군집, GT 콘, deskew·인지 통계 |
| Vehicle | 속도·요레이트(GT, 추정, 자이로) |

레이아웃 안의 사용자 스크립트 세 개(Foxglove User Scripts, 출력 `/studio_script/...`):
- `event_state`: 판정 노드의 `/ac/event/state`(JSON, docs/19)를 필드로 풉니다. 단계, 랩 시간, 현재 시간, 계시 합, 콘·페널티, 공식 기록, DNF 사유, 정지 판정.
- `solve_stats`: `/ac/viz/drive/debug`에서 최근 600 프레임의 solve p50·p99·최대, act() p99, fallback 비율, 누적 hung 수, 마감(0.1 s) 초과 수, 시각화 발행 시간 p99.
- `est_error`: `/ac/estimation/odom`을 stamp가 같은 GT odom과 비교합니다. 같은 stamp가 없으면 가장 가까운 이전 것을 쓰고, 그 나이를 `gt_age_ms`로 냅니다.

## 3. 새 토픽

| 토픽 | 형식 | 누가 | 내용 |
| --- | --- | --- | --- |
| `/ac/viz/drive/debug` | `ac_msgs/DriveDebug` | `drive.py --env ros` | 제어기 프레임마다 1개(best effort). 값은 프레임 로그(`frames.py`의 `log__<key>`)와 같습니다 |
| `/ac/viz/drive/plan` | `visualization_msgs/Marker` LINE_STRIP | `drive.py` | MPC 예측 경로, 노드마다 한 점(N + 1개), 세 프레임에 한 번(20 Hz). MPC가 이 프레임의 계획으로 몰지 않으면(launch, trim, tail, stop) DELETE |
| `/ac/viz/drive/ref` | `visualization_msgs/Marker` LINE_STRIP | `drive.py` | 제어기가 따라가는 경로(최대 500점), latched. 인지 refit으로 경로가 10 cm 넘게 움직였을 때만 다시 보냅니다 |
| `/ac/viz/perception/map` | `visualization_msgs/MarkerArray` | `perception_course.py` | `/ac/perception/map`(ConeArray)과 같은 지도, 2 Hz, 콘마다 원기둥 |

`DriveDebug` 필드([ros2/src/ac_msgs/msg/DriveDebug.msg](../ros2/src/ac_msgs/msg/DriveDebug.msg)):
- 누구의 값인가: `source`(실행 주행기 "primary", 또는 실행 주행기가 MPC가 아닐 때 첫 MPC shadow "shadow:<이름>"), `driver`(클래스 이름).
- 상태: `mode`(launch / mpc / tail / recover / trim / fallback / stop), `why`(fallback 이유), `phase`(0 계시 구간, 1 정지), `event_phase`(Skidpad entry / right_1 / right_2 / left_1 / left_2 / exit / stopping, Accel staging / run / braking).
- 명령: `steer`, `throttle`, `brake`(실행된 값, 액추에이터 모델 뒤).
- 속도: `vx`, `v_ref`. 그립: `grip`, `mu_hat`, `mu_sd`.
- 솔버: `slack`, `slack_max`, `slack_at`(가장 큰 slack의 제약@노드), `solve_ms`, `wall_ms`, `status`(-4 = hung: 마감 놓침), `qp_iter`, `fallback`, `shadow_ms`.
- 회복 깔때기(`mpc_recover`, docs/10 §15): `funnel_open`, `funnel_onset`(미끄러짐이 시작된 프레임), 한계를 넘은 양 `funnel_ell`, `funnel_alpha_f_deg`, `funnel_alpha_r_deg`(미끄러지지 않으면 NaN).
- 트랙션 컨트롤: `tc_slip`, `tc_req`, `tc_cut`. 추정: `est_vx`, `est_vy`, `est_yaw_rate`. 슬립각: `alpha_f0`, `alpha_f_pred`(deg). 경로 위치: `s`, `n`.
- `pub_ms`: 앞 프레임의 시각화 발행에 든 시간.
- 그 프레임에 계산하지 않은 값은 NaN입니다(launch·stop 중 MPC 필드, 슬립이 목표 아래일 때 `tc_req`).

`/ac/viz/...` 토픽은 사람이 보는 정보라 ROS 계약(docs/16 §2) 밖입니다. 스택 노드가 이것을 구독하면 안 되고, 그래프 대조는 발행만 빼고 봅니다.

## 4. 드라이브 루프에 드는 비용

발행은 `drive.py`의 `after_send` 자리에서 합니다. 명령을 보낸 직후, 다음 프레임을 기다리는 동안, shadow 주행기 다음이자 젊은 세대 가비지 컬렉션(`lowprio.LoopGC.tick`, docs/16 §2.2) 바로 앞에서 돕니다. 명령보다 먼저 돌지 않습니다. 따로 스레드를 두지 않은 이유는 Python 스레드가 하나 더 있으면 솔버 호출과 GIL을 다투기 때문입니다(F1). 그래서 실행 명령의 지연에는 더해지지 않고, 다음 프레임까지 남은 시간에서만 씁니다.

측정(Skidpad 미션 1회, 발행 한 번의 wall time, `meta.json`의 `results[].viz`):

| 실행 | 프레임 | 평균 | p50 | p99 | debug만 보낸 프레임 p99 | 계획도 보낸 프레임 p50 / p99 |
| --- | --- | --- | --- | --- | --- | --- |
| mock(도메인 63, 기능 시험, K1의 LoopGC) | 1549 | 0.31 ms | 0.19 ms | 1.2 ms | 0.39 ms | 0.50 / 3.5 ms |
| 게임 1 | 1530 | 0.39 ms | 0.19 ms | 2.3 ms | 0.35 ms | 0.61 / 3.5 ms |
| 게임 2 | 1486 | 0.48 ms | 0.22 ms | 3.1 ms | 0.62 ms | 0.62 / 3.9 ms |
| 게임 3(K1의 LoopGC) | 1503 | 0.32 ms | 0.20 ms | 0.87 ms | 0.27 ms | — / 3.6 ms |

- 프레임 주기 16.7 ms(60 Hz)의 2~3 %입니다. 계획 프레임의 꼬리는 기계 부하에 따라 달라집니다(측정 때 CPU 사용률 90 % 이상, 다른 작업이 함께 돎).
- 발행을 켠 미션과 끈 미션(같은 mock 미션)의 solve 마감 초과는 둘 다 0, 명령 간격 p99는 27 / 25 ms였습니다.
- 게임 1·2는 K1의 GC 변경 전입니다. 게임 2의 최대 136 ms는 발행 자체가 아니라 그 안에서 시작된 Python 전체 가비지 컬렉션(135 ms)이었습니다. 지금은 주행 중 자동 컬렉션이 꺼져 있고(`LoopGC`) 메시지 객체를 한 번 만들어 매 프레임 값만 채우므로, 발행이 젊은 세대에 남기는 객체는 프레임당 평균 1.6개입니다. 젊은 세대 컬렉션 수는 켰을 때 49번, 껐을 때 50번이었습니다.
- K1의 구간 시간(`cmd_gaps.sections_ms`)으로 보면 `send` 구간(shadow + 발행 + 젊은 세대 컬렉션) p99는 켰을 때 2.3 ms, 껐을 때 0.4 ms입니다. 발행은 그 구간의 87 %입니다(`results[].viz.send_section_ms`, `share_of_send`). 명령 간격 최대는 켰을 때와 껐을 때 모두 39 ms였고, 50 ms를 넘은 명령은 없었습니다(mock, K1 기준). 게임 3에서는 `send` p99가 1.1 ms였습니다. 50 ms를 넘은 명령이 한 번(84 ms) 있었는데, 앞 프레임이 게임의 다음 프레임을 70.7 ms 기다린 탓이었습니다(`late[].prev_frame_ms`의 wait).

끄기: `drive.py --viz off` 또는 환경변수 `LAPLAB_DRIVE_VIZ=off`(`realcar_bringup`처럼 `drive.py`를 띄우는 도구에도 그대로 전해집니다). 매 에피소드 결과(`meta.json`의 `results[].viz`)에 p50·p99·최대와 보낸 수가 남습니다.

## 5. 검증

- 기능 시험 [tests/python/test_drive_viz.py](../tests/python/test_drive_viz.py)(slow, 약 3분, 미션 두 번): `realcar_bringup --mock`(ROS 도메인 63, 43은 거부)으로 실차 스택 전체(DynEnv 플랫폼, AS 노드, 코스 노드, MPC + 추정기)를 Skidpad 미션으로 돌리며 같은 도메인에서 토픽을 받습니다.
  - debug가 제어기 프레임마다 오고(프레임 로그 행의 95 % 이상, 같은 주기), 메시지마다 프레임 로그의 같은 t 행과 값이 같습니다.
  - 코스 단계가 entry → right_1 → right_2 → left_1 → left_2 → exit → stopping 순서로 지나갑니다.
  - 계획은 모두 N + 1점이고, 차에서 시작해 참조 경로 위에 있습니다. 인지 콘 지도는 트랙 콘 위에 있습니다.
  - 발행 비용: 평균 < 0.5 ms, debug만 보낸 프레임 p99 < 1 ms. 발행을 끈 같은 미션(`--viz off`)에서는 `/ac/viz` 토픽이 없고, 켠 미션의 놓친 solve 마감이 끈 미션보다 많지 않습니다. 어느 프로세스든 죽거나 미션 판정이 실패하면 시험도 실패합니다.
- 브리지 점검: `foxglove_bridge`(`foxglove.yaml`, 따로 띄운 포트)에 붙어 레이아웃이 쓰는 토픽이 실제로 광고되는지, 형식이 맞는지, 얼마나 자주 오는지 셌습니다(mock 도메인 63과 게임 도메인 43). 게임(acl_proving_ground, Skidpad 미션 세 번, 모두 판정 통과)에서:

  | 토픽 | 형식 | 주기(5 s 최대) |
  | --- | --- | --- |
  | `/ac/viz/drive/debug` | `ac_msgs/msg/DriveDebug` | 60 Hz |
  | `/ac/viz/drive/plan` | `visualization_msgs/msg/Marker` | 20 Hz |
  | `/ac/viz/drive/ref` | `visualization_msgs/msg/Marker` | latched(에피소드마다 3~4번 다시 보냄) |
  | `/ac/viz/perception/map` | `visualization_msgs/msg/MarkerArray` | 2 Hz |
  | `/ac/drive/command`, `/ac/ground_truth/ego/odom`, `/ac/ground_truth/ego/pose`, `/ac/imu/data_raw` | | 60 Hz |
  | `/ac/as/state` | `ac_msgs/msg/AsState` | 20 Hz |

  `/ac/estimation/odom`(위치추정 노드), `/ac/event/state`(판정 노드), LiDAR 토픽(`/ac/lidar/...`, `/ac/viz/lidar/...`, `/ac/perception/stats`)은 그 노드를 띄울 때만 나옵니다. 이 점검에서는 띄우지 않았으므로 해당 패널은 비어 있었습니다.
