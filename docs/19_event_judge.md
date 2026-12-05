# 19. 이벤트 심판 노드 (`apps/laplab/judge.py`)

대회 계측 측(오피셜)의 역할을 sim에서 맡는 독립 노드입니다. 주행 스택과 무관하게 **게임 GT와 트랙 배치만** 보고 기록을 잽니다. 그래서 실차 스택(`realcar_bringup.py`), `drive.py`, 사람이 직접 모는 주행 어느 것이든 같은 기준으로 잽니다.

- 입력: `/ac/ground_truth/ego/odom`(프레임 시계 = 헤더 stamp, sim 초), `/ac/ground_truth/cones`(있으면 콘 접촉 판정에 게임의 콘 위치를 씀), `/ac/sensors/config`의 vehicle 블록(차 footprint; `--vehicle` 파일이 있으면 그 파일), `tracks/<id>.json`(배치; git에 없음).
- 비상 정지 신호: `/ac/as/car`(RES), `/ac/as/state`(AS EMERGENCY), `/ac/drive/state`(플랫폼의 disarm, 런처 비상 정지의 drive 인수). 3.3절.
- 스택의 주행 토픽(`/ac/drive/command`, 인지·코스 토픽)은 보지 않습니다.
- 계측·콘 접촉·정지 판정은 코스 코드를 그대로 import해서 씁니다: `skidpad.SkidpadTimer`, `SkidpadCourse.stop_check`, `accel.AccelTimer`. 심판이 더하는 것은 런의 생애(대기, 출발 감지, 단계, 정지 판정 시점, 리셋, 로그)뿐입니다.

## 1. 실행

```bash
# 게임(relay가 도는 domain 43). 이벤트는 UI가 /ac/event/select로 고르거나 여기서 처음부터 고름
pixi run python apps/laplab/judge.py --event skidpad --track acl_proving_ground-all \
    --vehicle data/notes/s2/game_sensors.json
# 선택만 바꾸기 (다른 터미널)
ros2 topic pub --once /ac/event/select std_msgs/msg/String \
    "{data: '{\"event\": \"acceleration\", \"track\": \"acl_proving_ground-all\", \"driver\": \"manual\"}'}"
```

- `--runs N`: 기록된 런이 N개가 되고 2초 뒤 종료(점검용). `--seconds S`: S초 뒤 종료. 그 밖에는 Ctrl+C까지 돕니다.
- `--domain N`: 프로세스 안에서 ROS 도메인을 정합니다(테스트는 74, 게임 그래프는 43).
- `--stop-fail dnf|penalty`, `--stop-penalty-s`, `--cone-penalty-s`: 처음 선택의 규칙 값(2장).
- `--log-dir`(기본 `data/events/`), `--tracks-dir`(기본 `tracks/`), `--odom`(기본 GT odom).

## 2. 선택 (`/ac/event/select`)

`std_msgs/String` JSON, reliable. 노드는 volatile과 transient local 구독을 둘 다 두므로, UI가 latched로 보내면 나중에 켠 심판도 마지막 선택을 받습니다.

```json
{"event": "skidpad" | "acceleration" | "none", "track": "acl_proving_ground-all", "driver": "stack" | "manual", "scoring": "ksae",
 "stop_fail": "dnf", "stop_penalty_s": 2.0, "cone_penalty_s": 2.0}
```

- `event`: `accel`도 `acceleration`으로 받습니다. `none`은 **계측 해제**입니다: 바로 phase `idle`, `reason: measure_off`. 진행 중인 런은 버립니다(로그에 남기지 않음, 상태의 `discarded_run_id`에 그 `run_id`). 런처의 "계측 해제" 버튼이 이것을 보냅니다.
- `track`: `tracks/<id>.json`. `skidpad_std` / `accel_std`(또는 빈 값)는 규정 합성 배치입니다.
- `scoring`: Skidpad만. `ksae`(기본), `fs`, `laps4`(`SkidpadCourse.SCORINGS`).
- `driver`: 보고용 표시일 뿐 판정에 영향이 없습니다.
- 규칙 값(빼면 기본값, `judge.RULES`):

| 키 | 기본 | 뜻 |
|---|---|---|
| `stop_fail` | `dnf` | 정지 실패(3.1, 3.2) 처리: `dnf`면 DNF `stop_fail`, `penalty`면 finished + `stop_penalty_s` |
| `stop_penalty_s` | 2.0 | `penalty` 모드의 정지 실패 벌점(s) |
| `cone_penalty_s` | 2.0 | Acceleration 콘당 벌점(s) |

- 진행 중인 런에 같은 선택이 다시 오면 무시합니다. 다른 선택이 오면 진행 중인 런을 DNF `reselected`로 끝내고(로그에 남음) 새로 대기합니다. 끝난 런(finished / dnf) 뒤에 같은 선택이 오면 새 런으로 대기합니다.
- 고를 수 없는 선택(트랙 파일 없음, 그 트랙에 해당 이벤트 배치 없음)은 phase `idle`, `reason`에 `bad selection: ...`.

## 3. 런의 생애

- **출발 구역:** 코스의 출발 자세(base_link)에서 `START_AREA_M` = 3 m 안, 진행 방향과 60° 안.
  - Skidpad KSAE: 차 앞끝이 출발선(교차점의 계측선) 15 m 앞(`SkidpadCourse.STAGE_M`). `fs`는 M1.
  - Acceleration: 차 앞끝이 출발선 0.30 m 뒤.
- **staging → 출발:** 출발 구역 안에서 속도가 0.3 m/s를 넘으면 런이 시작됩니다(직전 정지 프레임부터 타이머에 넣으므로 선 통과 보간이 에피소드와 같음). 출발 구역을 굴러서 지나가도 시작됩니다.
- **리셋:**
  - 텔레포트(두 프레임 사이 이동이 `2 m + 1.5·v·dt`보다 큼, 또는 시계가 거꾸로 감): 진행 중이면 DNF `teleport`로 로그에 남기고 staging, 새 `run_id`.
  - 끝난 뒤 출발 구역에 서 있으면(몰고 와서 세우든 옮기든) staging, 새 `run_id`.
  - 진행 중 출발 구역에 다시 들어오면(entry/run 단계 제외) DNF `reset` 후 staging.
- **정지(standstill):** 점수가 정해진 뒤 속도 ≤ 0.3 m/s가 되는 첫 프레임(`episode.py`의 정지 규칙과 같음). 그 프레임에서 정지 판정을 합니다. 점수 뒤 30 s 안에 서지 않으면 DNF `no_stop`.

### 3.1 KSAE Skidpad

- 단계: `staging → entry → right_1 → right_2 → left_1 → left_2 → exit → stopping → finished`(또는 `dnf`).
  - 계측선(교차점, 두 원 중심을 잇는 선) 통과 1–5번째가 단계를 나눕니다(`SkidpadTimer.crossings`, base_link 기준).
  - `exit`: 5번째 통과(점수 확정) 뒤, 차 뒤끝이 결승 마커 M5를 지나기 전. `stopping`: 그 뒤부터 정지까지.
- 기록(`official_s`, KSAE): **오른쪽 2번째 바퀴 + 왼쪽 2번째 바퀴**의 합 + 콘당 0.125 s. 각 원의 1번째 바퀴는 계측하지 않습니다(`timed: false`). 값은 `SkidpadTimer.result()["record_s"]` 그대로입니다.
- 콘: 차 footprint(뒤 `rear_m`, 앞 `front_m`, 좌우 `half_width_m`, 콘 반경 0.12 m)에 들어온 콘. 출발부터 정지까지 셉니다.
  - 에피소드(`episode.py`)의 타이머는 drive-out이 정지 단계로 넘어간 뒤의 프레임을 타이머에 넣지 않으므로 그 구간의 콘은 세지 않습니다. 심판은 셉니다(오피셜 기준). 깨끗한 런에서는 차이가 없습니다.
- 정지 판정(`SkidpadCourse.stop_check`): 정지 자세에서
  - 앞끝이 탈출 직선의 마지막 콘 쌍(정지선)을 넘지 않음: `nose_to_last_cone_m` ≥ 0,
  - 뒤끝이 M5를 지남, footprint가 탈출 차선 폭 안, 점수 뒤 차선을 벗어난 적 없음.
  - 정지선은 `SkidpadGeometry.stop_area()`: 콘으로 줄 선 탈출 차선의 끝(두 쪽 줄 중 먼 쪽, `area_source: cones`), 없으면 M5에서 6 m(`fallback`). **게임의 GT 콘(`/ac/ground_truth/cones`)으로 계산합니다**: 심판은 오피셜이므로 스택이 지도에 올린 콘에 기대지 않습니다. GT 콘을 아직 못 받았으면 트랙 JSON의 콘으로 계산하고 `cones_source: track`으로 표시합니다.
  - **정지 실패**: 앞끝이 마지막 콘을 넘음(`stop_past_last_cone`), 피니시 뒤 차선을 벗어남(`exit_off_course`), 차선 밖에서 섬(`stop_out_of_lane`). `stop_fail: dnf`(기본)면 DNF `reason: stop_fail`, `reason_detail`에 위 이유(기록 null, 랩 시간은 남김). `penalty`면 finished, 기록 = R2 + L2 + 콘 + `stop_penalty_s`, `reason_detail`에 이유.
  - 결승 마커 전에 섬(`stop_before_finish`)은 모드와 관계없이 DNF. 원 안에서 멈춘 차는 타이머의 `timeout`(60 s) DNF.
- 그 밖의 DNF는 타이머의 것: `off_course`(차 전체가 차선 밖), `spun`, `stuck`(6 s 진척 없음), `timeout`(60 s), `wrong_laps`.

### 3.2 Acceleration

- 단계: `staging → run → braking → finished`(또는 `dnf`).
- 계측(`AccelTimer`): 차 앞끝이 출발선을 지날 때부터 결승선(`AccelCourse.length_m`: 트랙 JSON의 출발선 → 결승선 거리, 규정 배치 75 m)을 지날 때까지. 시계는 **결승선에서 멈춥니다**. 기록 = 시간 + 콘당 `cone_penalty_s`(2 s).
- `braking`: 결승선 뒤 정지까지. 결승선 뒤에 콘(제동 차선)이 있으면 정지 판정을 합니다: 앞끝이 그 마지막 콘을 넘음(`stop_past_last_cone`), 제동 중 차선을 벗어남(`exit_off_course`)이면 정지 실패(처리는 3.1과 같음). 결승선 뒤에 콘이 없으면 `stop.nose_to_last_cone_m`은 null이고 정지는 보고만 합니다(`stop.in_lane`, `stop.zone_end_m`).
- DNF: `off_course`, `spun`(60°), `stuck`(4 s), `timeout`(30 s), `no_stop`.

### 3.3 비상 정지

진행 중인 런(entry부터 stopping/braking까지)에 아래 신호가 오면 그 자리에서 DNF `reason: emergency`로 끝내고 로그에 남깁니다. 상태는 바로 한 번 보냅니다(신호에서 0.5 s 안).

| `estop.cause` | 신호 |
|---|---|
| `res` | `/ac/as/car`의 `emergency_stop`이 false → true (RES, 정지 버튼) |
| `as_emergency` | `/ac/as/state`가 EMERGENCY로 바뀜(`detail`에 AS의 reason) |
| `launcher_estop` | `/ac/drive/state`의 owner가 `launcher_estop`으로 armed (런처 비상 정지의 drive 인수) |
| `lease_timeout`, `panic`, `res`, `fault` | `/ac/drive/state`가 armed → disarmed, `disarm_reason` TIMEOUT(1) / PANIC(4) / RES(9) / FAULT(10) |

- 런처의 RES는 `/ac/as/car` RES, AS EMERGENCY, drive 인수를 거의 동시에 일으키므로 먼저 도착한 하나가 `cause`가 됩니다.
- 모두 바뀌는 순간(edge)만 봅니다: 심판이 켜지기 전부터 latched된 EMERGENCY는 런을 끝내지 않습니다.
- `estop`: `{cause, source(토픽), detail, stamp, wall, phase(그때의 단계)}`. `reason_detail`에도 `cause`.

## 4. 출력 (`/ac/event/state`, schema `laplab-event/1`)

`std_msgs/String` JSON, reliable + transient local, depth 1(마지막 상태가 latched). 10 Hz, 그리고 phase가 바뀌는 프레임에서 바로 한 번.

| 키 | 뜻 |
|---|---|
| `schema` | `"laplab-event/1"` |
| `stamp` | 마지막으로 처리한 GT 프레임의 sim 시각(s). 처리한 프레임이 없으면 null |
| `wall` | 보낸 시각(unix s) |
| `event` | `skidpad`, `acceleration`, `none` |
| `track`, `driver` | 선택 그대로 |
| `scoring` | Skidpad: `ksae`/`fs`/`laps4`; Acceleration: `accel` |
| `record_rule` | 기록 규칙 설명 문자열(예: `R2 + L2 + 0.125 s/cone`) |
| `run_id` | 런마다 새로(`YYYYmmdd-HHMMSS-<event>-<n>`) |
| `phase` | Skidpad: `staging, entry, right_1, right_2, left_1, left_2, exit, stopping, finished, dnf`; Accel: `staging, run, braking, finished, dnf`; 해제: `idle` |
| `laps` | `[{name, t_s, timed}]`, 끝난 구간만. Skidpad `right_1, right_2, left_1, left_2`; Accel `run` |
| `current_s` | 지금 구간의 경과 시간: entry는 출발부터, 랩은 마지막 통과부터, exit/stopping은 점수 확정부터, run은 출발선부터(넘기 전 0), braking은 결승선부터. staging·finished·dnf는 null |
| `timed_sum_s` | 끝난 계측 랩의 합(KSAE에서는 R2 + L2) |
| `cones`, `cone_ids`, `cones_hit_xy` | 접촉 콘 수, 코스 콘 목록의 번호(Skidpad: GT 콘 순서, 없으면 트랙 JSON 순서; Accel: 그 차선의 콘만 추린 목록), 접촉 콘의 위치 [x, y] |
| `penalty_s` | 콘 벌점 합 |
| `official_s` | 기록. 점수가 정해진 뒤(exit부터) 값이 있고, 정지 판정 실패나 DNF면 null |
| `stop` | `{standstill, nose_to_last_cone_m, in_lane, in_area, ...}`. 점수 뒤에는 매 프레임 현재 자세로 갱신, 정지하면 그 자세로 고정. Skidpad는 `rear_past_finish_m`, `area_m`, `area_source`도 |
| `dnf`, `reason` | DNF 여부와 이유(위 목록). 계측 해제 뒤 idle이면 `measure_off` |
| `reason_detail` | `stop_fail`의 세부(`stop_past_last_cone` 등; `penalty` 모드의 finished에도), `emergency`의 `cause` |
| `estop` | 비상 정지로 끝난 런: `{cause, source, detail, stamp, wall, phase}`(3.3). 그 밖에는 null |
| `stop_penalty_s` | 정지 실패 벌점(`penalty` 모드), 없으면 0 |
| `rules` | 이 선택의 규칙 값 `{stop_fail, stop_penalty_s, cone_penalty_s}` |
| `discarded_run_id` | 계측 해제로 버린 런(idle에서만, 있을 때) |
| `v_mps` | 마지막 프레임의 속도 |
| `vehicle` | 판정에 쓴 footprint `{front_m, rear_m, half_width_m, source}`(`file:<이름>`, `sensors_config`, `default`) |
| `cones_source` | `gt`(GT 콘 토픽: 콘 접촉과 Skidpad 정지선이 이것에서 나옴) 또는 `track`(트랙 JSON) |
| `frames` | 이 런에서 타이머에 넣은 프레임 수 |
| `splits`, `v_finish_mps` | Accel만: 10/20/40/60 m 구간 시간, 결승선 속도 |
| `at_start` | staging에서만: 차가 출발 구역 안에 있는지 |

키는 더해질 수 있지만 위 키의 뜻은 바꾸지 않습니다(바꾸면 schema 버전을 올립니다).

## 5. 로그

끝난(finished) 런과 DNF 런마다 그 순간의 상태 한 줄을 `data/events/<YYYY-MM-DD>.jsonl`에 덧붙입니다(git에 없음). 나중의 런 기록 화면이 읽습니다.

## 6. 검증

- `tests/python/test_judge.py`(둘 다 slow):
  - DynEnv 닫힌 루프(Skidpad KSAE: 규정 배치와 설치돼 있으면 ACL 배치; Acceleration 규정 배치)의 GT 프레임을 심판에 흘려, 랩·콘·기록·정지 판정이 에피소드 타이머와 한 프레임 안에서 같음.
  - 심판 노드를 별도 프로세스로 ROS domain 74(LOCALHOST)에서 띄우고(43 거부), 손으로 만든 수동 주행 궤적을 GT odom으로, 탈출 차선 콘이 있는 GT 콘을 latched로 보냄(트랙 JSON에는 탈출 차선 콘이 없어 파일만으로는 fallback 정지선; 심판의 정지선은 GT 콘의 25 m): 랩 시간이 궤적 기하에서 구한 값과 한 프레임 안, 콘 접촉에 0.125 s/개, 앞끝이 마지막 콘을 0.5 m 넘으면 DNF `stop_fail`/`stop_past_last_cone`(같은 주행을 `stop_fail: penalty`로 하면 finished, 기록 + 2 s), 주행 중 출발점으로 텔레포트하면 DNF `teleport` 후 staging, right_2 중 계측 해제는 idle이고 로그 없음, right_2 중 AS EMERGENCY와 lease TIMEOUT은 각각 0.5 s 안에 DNF `emergency`(cause, source), 런마다 로그 한 줄. 프로세스가 죽으면 실패.
- `tests/python/test_launcher.py`(slow): 런처가 띄운 심판 + `dyn_platform.py` + AS 노드로, Skidpad 출발 자세에서 달리는 차에 런처 비상 정지를 누르면 심판이 0.5 s 안에 DNF `emergency`, 타이밍 패널에 원인과 토픽, 로그 한 줄. 계측만 주행에서 정지 실패 DNF 표시, 타이밍 패널의 "계측 해제"로 주행 중 idle(로그 없음).
- 게임 점검 결과는 아래 7장에 적습니다.

## 7. 게임 점검 (2026-12-04)

ACL Proving Ground `all` 레이아웃, ucm_2016, 실차 스택 1회(`realcar_bringup.py --game acl_proving_ground-all --mission skidpad --episodes 1`, 판정 PASS) 옆에서 심판을 main relay(domain 43)에 붙여 같은 런을 쟀습니다.

| | 스택 보고 | 심판 | 차이 |
|---|---|---|---|
| R2 | 4.9102 s | 4.9110 s | 0.8 ms |
| L2 | 4.8046 s | 4.8042 s | 0.4 ms |
| 기록(R2 + L2 + 콘) | 9.7148 s | 9.7152 s | 0.4 ms |
| 콘 | 0 | 0 | |
| 정지: 앞끝 → 마지막 콘 | 0.84 m (GT 배치 `stop_area_gt`; 스택 자기 지도 0.82 m) | 0.83 m (GT 콘) | 0.01 m |
| 정지 구역 | in | in (`area_m` 15.0–21.5, `cones`) | |

- 차이는 한 프레임 안입니다. 둘 다 GT odom 프레임으로 재지만, 스택의 에피소드는 컨트롤러가 늦은 프레임을 건너뛰므로(심판 1583 프레임, 스택 1247 프레임) 선 통과 보간 구간이 조금 다릅니다.
- 계측하지 않는 1번째 바퀴: R1 5.80 s, L1 5.06 s(출발 가속과 grip 학습 구간).
