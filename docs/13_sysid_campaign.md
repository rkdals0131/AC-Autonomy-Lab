# 13. 시스템 식별 캠페인 (`campaign.py`, `sysid_catalog.py`, `sysid_ident.py`)

공터에서 할 수 있는 식별 기동을 한 번에 모두 무인으로 달리고, 그 데이터를 두고두고 쓰기 위한 도구입니다. 차에 맞춰 스스로 크기를 정하므로(probe) 다른 AC 차와 나중의 실차에도 같은 캠페인을 그대로 씁니다. 기존 `maneuvers.py`(docs/03 §8)의 기동 원형과 기록 형식(`runs.jsonl`, `traj/`)을 그대로 이어받아, `bagdata.py --runs`·`dynfit.py`·`gapeval.py`가 캠페인 세션을 바로 읽습니다.

| 파일 | 하는 일 |
|---|---|
| `apps/laplab/sysid_catalog.py` | 기동 카탈로그: 경로(`PathRef`, 차선, 이중 차선 변경), 새 기동 클래스, probe → 카탈로그 스케일링(`build_catalog`), 기동별 들뜸 표(`EXCITES`) |
| `apps/laplab/campaign.py` | 무인 실행기: probe, 계획 고정(`plan.json`), 기동마다 체크포인트, 재시도, 게임 감시, 진행·ETA(`state.json`), 설계 점검(`--check`), bag → npz 후처리(`--post-only`) |
| `apps/laplab/sysid_ident.py` | 게임 없이 식별성 점검: 정답을 아는 DynEnv로 캠페인을 달려 합성 bag(npz)을 만들고 dynfit으로 맞춘 뒤 정답과 비교, 기동 묶음 빼기(ablation). 정답지(acdata) 채점 |

## 1. 실행

```powershell
# 게임: relay를 켜고 Practice를 ACL Proving Ground `open`(권장) 또는 `all`로 띄움. MCAP 녹화기는 따로 켜 둠.
pixi run --manifest-path pixi.toml python apps/laplab/campaign.py --session sysid_campaign1 --agent sysid-campaign
# 같은 명령을 다시 실행하면 이어서 달림 (끝난 기동은 건너뜀, 실패한 기동은 다시 시도)
# 계획만 보기 (probe 값을 주거나 기본값)
pixi run python apps/laplab/campaign.py --session c1 --list --probe v_top=38,ay_lim=16.4,ax_brake=13,a_launch=5.5
# 일부만 / 시간 제한 (나머지는 다음 실행에서)
pixi run python apps/laplab/campaign.py --session sysid_campaign1 --only steady,longitudinal --hours 1
# 오프라인 설계 점검 (DynEnv) 과 끝난 세션의 점검
pixi run python apps/laplab/campaign.py --env dyn --dyn-model bridge/recordings/models/<model>.json --session d1
pixi run python apps/laplab/campaign.py --check sysid_campaign1
# 후처리만 다시 (bag 조각 → npz)
pixi run python apps/laplab/campaign.py --post-only sysid_campaign1
```

단계:

1. **probe** (차에 맞춘 크기): 긴 차선(공터 대각선)에서 발진 대기를 넣은 풀 스로틀 발진 → 공터 안에서 낼 수 있는 최고 속도 `v_top`과 발진 가속; 반경 20 m 원 속도 램프 → 한계 횡가속 `ay_lim`; 풀 브레이크 정지 → 제동 한계 `ax_brake`. `probe.json`. `--probe k=v,...`나 `--probe-json <다른 세션>/probe.json`으로 건너뜁니다.
2. **계획**: `build_catalog(probe, area)`가 속도·반경·진폭·차선 길이를 정하고 `plan.json`에 고정합니다. 이어 달릴 때는 이 파일을 그대로 써서 같은 기동이 같은 id로 돕니다(`p<pass>_<번호>_r<반복>_<이름>`).
3. **기동**: 시작 자세로 teleport → 기동 → 정지 → 해제. 런마다 `runs.jsonl`에 한 줄(종류, 파라미터, 상태, 시뮬 시각 구간, DriveControl epoch, 벽시계 구간, 요약, 공터 가장자리·계측선까지 최소 거리)과 10 Hz 궤적 `traj/<id>.json`.
4. **후처리** (게임, 모든 기동 완료 시 자동): 캠페인 벽시계 구간과 겹치는 MCAP 조각을 `bagdata.py --runs runs.jsonl`로 `npz/`에 변환합니다(프레임마다 기동 종류 라벨). 아직 녹화 중인 조각은 partial로 표시하고, `--post-only`를 다시 돌리면 바뀐 조각만 다시 변환합니다. 끝에 dynfit 명령 예시를 출력합니다.

## 2. 카탈로그

모든 크기는 probe 값과 공터에서 나옵니다(절댓값 없음). 표의 개수는 ACL `all` 공터(250 × 320 m)의 계획이고, 게임 시간은 DynEnv v1으로 전체를 달린 설계 점검(§5)의 값입니다(probe가 DynEnv에서 `v_top` 41.7 m/s, `ay_lim` 15.4, `ax_brake` 14.0을 냄).

| 종류 | 묶음 | 런 | 게임 분 (v1) | 경로 | 내용 | 식별하는 것 |
|---|---|---:|---:|---|---|---|
| `circle` | steady | 22 (+probe 1) | 23.3 | 공터 중심 원 | 반경 8·12·20·35 m(각 2회)·50·70·(r_top)·100 m, 양방향, 속도 램프로 한계까지 → 유지 | 속도별 한계 횡가속(마찰·속도 그립·다운포스), 언더스티어 구배, 횡 하중 이동, 고속 정상상태 |
| `circle_stairs` | steady | 6 | 3.1 | 원 15·35·최대 반경 | 한계의 30·50·70·85 % 횡가속에 해당하는 일정 속도를 4초씩 | 일정 속도 정상상태 점, 다운포스, 공기저항 + 선회 저항, 한계 아래 횡력 곡선 |
| `steer_slow` | steady | 2 | 1.0 | 공터 중심 | 2.5 m/s에서 조향 0.1–1.0 계단, 양방향 | 조향 맵, Ackermann(안·바깥 바퀴), 기하, 저속 구름저항 |
| `steer_chirp` | transient | 6 | 3.1 | 최대 반경 원 | v_top의 30·50·70 %, 0.3→4 Hz 로그 스윕 20초, 약한 경로 피드백 위에 | 주파수 응답: Iz, lf, 코너링 강성, 조향 컴플라이언스, relaxation, 지연 |
| `steer_prbs` | transient | 6 | 2.7 | 최대 반경 원 | 같은 속도, 최대 길이 PRBS(비트 0.15초) 15초 | 같은 것, 광대역(교차 확인) |
| `sine_dwell` | transient | 8 | 1.4 | axis 차선 | 0.7 Hz 사인 + 두 번째 정점에서 0.5초 유지, 진폭 1.5·3·5·7 × A, 양방향, 스로틀 놓음 | 큰 슬립 과도 응답, 뒤 포화, 요 감쇠 |
| `lane_change` | transient | 8 | 2.2 | axis 차선 | ISO 3888-1형 이중 차선 변경(3.5 m), 최대 곡률에서 한계의 40·60·80·95 % 횡가속, 양방향 | 폐루프 과도 검증(모델 전체) |
| `step_steer` | transient | 24 | 4.6 | axis 차선 | v_top의 25–70 %, 한계의 35·65·90 % 횡가속 상당 계단, 양방향 | 요·횡 계단 응답, 정상 이득 |
| `ramp_steer` | transient | 6 | 3.1 | axis 차선 | 일정 속도에서 조향을 천천히 올려 한계까지, 양방향 | 한계까지의 언더스티어 구배, 한계 균형 |
| `circle_pedal` | combined | 72 | 13.2 | 원 12·20·35 m | 한계의 70·90 %에서 조향 고정 후 스로틀 0.5/1, 리프트오프, 브레이크 0.3/0.6/1.0, 양방향 | 결합 슬립(마찰 타원), 종 하중 이동, 제동 배분, 출구 구동 |
| `trail_brake` | combined | 12 | 1.6 | axis 차선 | 브레이크 0.3/0.6/1.0을 밟으며 조향 램프(코너 진입), 양방향 | 감속 중 결합 슬립, 하중 이동과 제동 배분, 제동 중 요 안정 |
| `exit_throttle` | combined | 8 | 2.0 | 원 15·30 m → axis 차선 | 원에서 한계 85 %, 스로틀 0.6/1.0과 함께 조향을 1.5초에 풀며 직진 | 구동 중 결합 슬립, 앞뒤 토크 배분, LSD, 트랙션 한계 |
| `launch` | longitudinal | 10 (+probe 1) | 3.3 | long 차선 | 발진 대기(브레이크 1.5초, 끝 0.5초 스로틀 0.6) 후 스로틀 0.3–1.0 고정, 각 2회 | 토크 맵(앞·뒤, 속도별), 바퀴 관성, 종 슬립 곡선, 종 하중 이동, 출력 한계 |
| `thr_step` | longitudinal | 9 | 1.9 | long 차선 | v_top의 15·35·55 %에서 스로틀 0.3/0.6/1.0 계단 4초 | 속도별 토크 맵, 스로틀 응답 지연 |
| `brake` | longitudinal | 15 (+probe 1) | 2.7 | long 차선 | v_top의 30·50·75 %에서 브레이크 0.15–1.0으로 정지 | 브레이크 토크(앞·뒤), 잠김, 제동 마찰, 종 하중 이동 |
| `throttle_off` | longitudinal | 6 | 1.1 | long 차선 | 2·3·5·8 m/s와 v_top의 40·60 %에서 페달을 놓음 | 회생·코스트 토크(속도별), 구름저항 |
| `coast` | longitudinal | 8 | 3.5 | long 차선 | 차선이 허락하는 최고 속도의 100·75·50·30 %에서 페달 놓고 v_top의 10 %나 공터 끝까지, 각 2회 | 공기저항, 구름저항, 코스트 토크(직선 구간) |
| `coast_circle` | longitudinal | 2 | 1.6 | 최대 반경 원 | 원에서 높은 속도부터 3 m/s까지 페달 놓음, 양방향 | 전 속도 구간의 저항(곡선; 게임의 바퀴 힘으로 선회 저항 분리), 속도별 하중 |

합계 230런 + probe 3런. `EXCITES`(코드)에 dynfit 파라미터 이름으로 같은 표가 있습니다.

- 종류 이름은 `maneuvers.py`와 뜻이 같으면 그대로 씁니다. `launch`는 대기 단계를 넣은 발진이지만 이름이 같아 dynfit에서 계속 발진 에피소드입니다. `circle`은 파라미터와 원 중심(공터 중심)이 같아 `gapeval`·`dynfit --limit-session`이 `maneuvers.make("circle")`로 다시 달릴 수 있습니다.
- 차선: `long`은 계측선에서 먼 대각선(고속 종방향 기동), `axis`는 긴 변을 따라 공터 가운데를 지나는 직선(옆으로 도는 기동). 원은 공터 중심입니다.
- 원 반경: 8·12·20·35 m(기존과 비교용, 두 번씩) + 50·70·100 m(공터가 허락하는 만큼) + 한계가 최고 속도 근처에 오는 반경 `v_top² / (1.25 ay_lim)`.
- 큰 원 램프는 속도가 더 오르지 않으면 끝나고 원인을 `marks.limit_cause`에 남깁니다: `wide`·`slip`(그립 한계), `power`(풀 스로틀에서 램프를 못 따라감), `stall`, `v_end`.

## 3. 무인 실행의 견고성

- **체크포인트:** 기동 하나가 끝날 때마다 `runs.jsonl`에 추가합니다. 강제 종료로 잘린 줄은 읽을 때 버립니다. 실패한 기동은 `failures.jsonl`에 남고 다음 실행에서 다시 시도합니다.
- **재시도:** 사람이 아닌 중단(`arm_not_confirmed` 등)은 `--retries`(기본 2)만큼 다시 합니다. stale 데이터·relay 정지는 drive.py의 `RosSession`처럼 ROS 노드를 다시 만듭니다. 연속 `--max-fail`(기본 3)개 기동이 실패하면 멈춥니다(같은 고장으로 카탈로그를 다 태우지 않도록).
- **게임 일시정지:** `--pause-wait-s`(기본 600초)까지 기다리고, 넘으면 멈춥니다.
- **AC 크래시:** 기동 전과 중단 때마다 `acs.exe`(`--game-process`)를 확인하고, 없으면 바로 멈춥니다(exit 4). 시작할 때 게임이 없으면 시작하지 않습니다.
- **사람 개입:** USER_BRAKE·USER_STEER·F11은 즉시 멈춥니다(exit 2).
- **게임 잠금:** 실행 내내 `bridge/recordings/.game.lock`을 쥡니다(gamelock.py). 다른 주행기가 쥐고 있으면 시작하지 않습니다(exit 3).
- **세션 보호:** 세션이 다른 차나 트랙으로 기록됐으면 거부합니다.
- **진행:** `state.json`에 상태, 단계, 완료/전체, 현재 기동, 남은 시간과 ETA(추정치를 실제 비율로 보정), 재시작 수, 재개 명령, 종료 코드가 있습니다. `meta.json`의 `invocations`에 실행마다 시작·끝·종료 코드가 쌓입니다.
- **종료 코드:** 0 완료(또는 `--hours`/`--max-runs` 예산 도달), 1 실패 누적·오류, 2 사람 개입, 3 준비 안 됨(relay, 잠금, 게임 없음, 다른 차), 4 게임 프로세스 사라짐, 5 일시정지가 너무 김, 130 Ctrl+C. 어느 경우든 같은 명령으로 이어 달립니다.
- **bag:** 녹화는 메인 세션의 녹화기가 합니다. 런마다 벽시계·시뮬 시각 구간과 epoch을 남기므로 bag에서 기동을 찾을 수 있습니다.

## 4. 출력 (`bridge/recordings/sysid/<세션>/`, git 제외)

| 파일 | 내용 |
|---|---|
| `meta.json` | 형식 `laplab-sysid-campaign/1`, 차·트랙, 공터, 금지 구역(계측선), 차선, 차량 정보, 실행 기록 |
| `probe.json` | probe 결과(`v_top`, `ay_lim`, `ax_brake`, `a_launch`, 출처, 메모) |
| `plan.json` | 고정된 카탈로그와 런 목록(기동별 예상 시간), `EXCITES` |
| `runs.jsonl`, `traj/` | 런 기록(`maneuvers.py`와 같은 필드 + `group`, `role`, `wall_t0/1`, `edge_min_m`, `keepout_min_m`, `attempts`) |
| `failures.jsonl` | 포기한 기동과 이유 |
| `state.json` | 진행·ETA·상태 |
| `design.json`, `design.md` | 설계 점검(`--check`, 오프라인 실행 끝에 자동) |
| `npz/`, `post.json` | 후처리 결과(게임) |

## 5. 오프라인 설계 점검 (DynEnv)

ACL `all` 공터에서 카탈로그 전체(probe 포함 233–235런)를 DynEnv v1과 v0로 달렸습니다(2026-12-03, `--env dyn`, 결과는 `bridge/recordings/sysid/design_all_v1|v0/design.md`).

| | v1 | v0 |
|---|---:|---:|
| probe v_top / ay_lim / ax_brake (m/s, m/s²) | 41.7 / 15.4 / 14.0 | 46.8 / 15.0 / 13.8 |
| 런 (ok / truncated / aborted) | 235 (220 / 15 / 0) | 233 (213 / 20 / 0) |
| 공터 가장자리까지 최소 거리 (뒤축 기준) | 12.0 m | 11.1 m |
| 계측선(AC_TIME_0)까지 최소 거리 | 89 m | 89 m |
| 게임 시간 추정 (시뮬 시간 + 런당 0.5초) | 75 분 | 75 분 |

- 공터를 벗어나거나 계측선 15 m 안으로 들어간 런은 없습니다(위반 0). 스핀으로 중단된 런도 없습니다.
- truncated는 모두 의도한 끝입니다: 낮은 스로틀 발진·coast 구간이 공터 끝에서 멈춤(`area_edge`, 그때까지의 데이터는 유효), `exit_throttle` 직진 구간이 공터 끝에 닿음, v0의 반경 100 m 원이 45 m/s에서 한계를 넘어 10 m 넘게 밀려남(`off_path`).
- 큰 원에서 한계를 찾았습니다(v1): 50 m 19.2, 70 m 21.5, 90 m(r_top) 22.8 m/s²(41.4 m/s). 100 m는 최고 속도 근처에서 램프가 끝났습니다(`v_end`). 게임 기록이 없던 고속 정상상태 점입니다.
- 이 점검 뒤 PRBS 생성기의 LFSR 탭 오류(최대 길이가 아니라 펄스 하나만 나옴)를 고쳤습니다. 고친 PRBS 6런은 v1·v0 모두 따로 다시 달려 위반 0(최대 횡가속 20–25 m/s², 차체 슬립 6° 이하)입니다(`design_prbs_v1|v0`).
- DynEnv는 실시간의 약 5배라 저우선순위 프로세스 하나로 카탈로그 전체가 약 40–50분 걸립니다.
- **게임 시간:** 한 번 전체에 약 75분 + probe와 정지·teleport 여유로 **1.2–1.5시간**(sysid_map1에서 런당 벽시계 = 시뮬 + 0.49초를 확인). 후처리(bag → npz)는 조각당 몇 분입니다.

## 6. 공터 크기

| | `all` 공터 | `open` 패드 |
|---|---:|---:|
| 크기 | 250 × 320 m | 480 × 320 m |
| 가장자리 12 m 안의 최대 원 반경 | 113 m | 148 m |
| long 차선(대각선) / axis 차선 | 372 / 296 m | 544 / 456 m |
| probe 최고 속도 (DynEnv v1, 공터 끝에서 멈춤) | 41.7 m/s | 46.2 m/s |
| 가장 큰 원 (v1) | 90 m, 한계 22.8 m/s² @ 41.4 m/s | 100·110 m, 22–23 m/s² @ 44–45 m/s |
| 원의 가장자리 여유 최소 | 25 m | 50 m |
| 설계 점검 (v1) | 235런, 위반 0, 75분 | 235런, 위반 0, 76분 |

- **정상상태·과도·결합 슬립은 두 곳 모두에 들어갑니다.** 이 차의 한계 횡가속(약 15 m/s², 고속 22 m/s²)이면 반경 100 m 원에서 이미 최고 속도 근처입니다.
- **들어가지 않는 것: 직선 하나로 하는 전 속도 coast-down과 최고 속도.** DynEnv에서 스로틀 1로 40 m/s까지 143–201 m, 거기서 페달을 놓고 5 m/s까지 543 m(v1)–1176 m(v0)가 걸립니다(두 모델의 코스트 토크·저항이 크게 다름). 가장자리 여유까지 넣으면 직선 0.8–1.4 km가 필요하고, 가장 긴 차선은 544 m입니다. 지금은 속도 띠별 coast(각 띠가 공터 끝에서 잘림)와 큰 원에서의 `coast_circle`로 전 구간을 덮습니다. 원에서는 선회 저항이 섞이지만 게임이 바퀴별 힘을 주므로 분리할 수 있습니다. 최고 속도는 두 곳 모두 발진이 공터 끝에서 끝나 측정하지 못합니다(probe가 `v_top`을 "공터가 허락하는 최고 속도"로 씀).
- **권장: `open` 레이아웃**(이 레이아웃의 JSON에는 이벤트가 없어 `--area auto`가 패드 전체를 씀). 원 반경이 크고 발진 차선이 깁니다. 계측선(AC_TIME_0)은 두 레이아웃 모두 (250, −170)에 있어 최소 89 m(`all`)·190 m(`open`) 떨어집니다.
- **trackgen 제안(적용하지 않음):** 이 차와 앞으로의 차(Nordschleife에 쓸 더 빠른 차 포함)의 coast-down·최고 속도·고속 제동을 위해 `tools/trackgen/layouts.py`에 활주로 레이아웃을 추가합니다. 예: 지금 패드에 붙여 동쪽으로 1.5 km × 30 m 아스팔트 띠(x 240→1740, y −15…15; 같은 ACLPAD 표면과 10 m 격자). 끝에 정지 여유 150 m를 두면 60 m/s에서 마찰 0.6 g 제동까지 됩니다. 계측선은 (250, −170)에서 띠까지 155 m 떨어져 그대로 둘 수 있습니다. `Area`가 직사각형 하나라서 campaign.py에는 "패드 + 띠"의 두 상자를 받는 영역(또는 띠만 쓰는 `--area-box`)이 필요합니다. 띠에서는 long 차선이 띠를 따라가므로 카탈로그는 그대로 쓰고 coast 띠를 한 구간으로 합치면 됩니다.

## 7. 식별성 점검 (`sysid_ident.py`)

정답을 아는 모델로 캠페인을 달려 합성 bag을 만들고, 게임 데이터와 같은 경로(`dynfit.py --structured --limit-session`)로 맞춘 뒤 정답과 비교했습니다.

```powershell
pixi run python apps/laplab/sysid_ident.py gen --truth bridge/recordings/models/ucm_2016_dyn_v1.json --out bridge/recordings/sysid/_ident/v1v2
pixi run python apps/laplab/sysid_ident.py fit --data bridge/recordings/sysid/_ident/v1v2 --ablate steady,transient,combined,longitudinal
pixi run python apps/laplab/sysid_ident.py report --data bridge/recordings/sysid/_ident/v1v2
pixi run python apps/laplab/sysid_ident.py direct --data bridge/recordings/sysid/_ident/v1v2     # relaxation, 데이터 수준
```

- **정답:** v1 모델에 형식 /2 항을 켠 것(전달 지연 1프레임, 조향 컴플라이언스 τ 0.012 s(docs/07 §7의 "+1 프레임에 76 %"), 횡 relaxation 0.30 m, 속도 그립 `mu_y_v2` 1e-4 = 35 m/s에서 +12 %). 합성 기록기(`SynthRecorder`)는 bagdata.py와 같은 열(GT 자세·속도, 적용 페달, 바퀴별 힘·하중·슬립각·슬립비·바퀴 속도·각도, 가속도, 명령, armed/epoch, 기동 라벨)을 씁니다. 잡음 없음(게임 GT처럼).
- **데이터:** 캠페인 235런, 1.25시간(시뮬), 프레임 약 27만. 맞춤 한 번에 저우선순위로 약 13분. PRBS 수정 전에 만든 데이터라 `steer_prbs` 6런의 입력이 펄스 하나였습니다(235런 중 6런이라 아래 결론은 그대로로 봅니다).
- **전체 데이터 회복 오차** (상대 오차, `ident.md`):

| 잘 정해짐 (±2 % 안) | 조금 (2–10 %) | 안 정해짐 / 치우침 |
|---|---|---|
| 질량, 앞 하중 비율, lf, 횡·종 하중 이동, 다운포스와 앞뒤 배분, 공기저항, 앞·뒤 횡 최대 마찰(하중 0.6–1.5배), 코너링 강성, 최대 슬립각, 조향 맵(Ackermann 포함), 조향 컴플라이언스(정확), 지연, 앞 브레이크, 속도 10 m/s 이상 토크 맵, LSD | Iz −3.9, 구름저항 +2.9, 뒤 브레이크 −2.4, 앞 제동 최대 마찰 −1…−5, 저속(2 m/s) 토크 ±6 | **relaxation 0 (정답 0.30 m)**, 속도 그립 +9 %(35 m/s의 그립 비), 앞 구동 최대 마찰 −24 %, 뒤 제동 최대 마찰 +16 %, 바퀴 관성 −20 / −62 %, 코스트(스로틀 0) 토크 +25…+64 % |

- **묶음 빼기 (leave-one-group-out):** 대부분의 항목은 어느 한 묶음이 빠져도 거의 그대로입니다. 바퀴별 힘이 기록되므로 타이어·하중은 여러 기동이 겹쳐서 정합니다. 차이가 난 것:
  - `combined`(선회 중 페달, 트레일 브레이크, 출구 가속)를 빼면 뒤 제동 최대 마찰 +16 → +37 %, 뒤 구동 +5 → +19 %, 앞 바퀴 관성 −21 → −35 %: **결합 슬립 기동이 뒤 종방향 마찰을 정합니다.**
  - `transient`를 빼면 Iz −5.7 %, 구름저항 +7.6 %, 뒤 브레이크 −9 %, 뒤 바퀴 관성 −78 %.
  - `steady`·`longitudinal`을 빼도 바뀐 것이 작습니다(다른 기동의 가감속·선회가 대신함). 하지만 게임 데이터의 속도 범위를 넓히는 것은 큰 원과 coast뿐입니다(§5).
- **모든 변형에서 같은 오차 = 데이터가 아니라 맞춤 단계의 한계**입니다(dynfit 담당 C2에 전달):
  - relaxation: 구조 맞춤의 rollout 격자가 0을 고릅니다. 같은 데이터에서 보고된 슬립각이 기하 슬립각을 따라가는 지연을 직접 맞추면(`direct`) 앞 0.30–0.35 m(정답 0.30), 뒤 0.38–0.45 m가 나오고, 지연 없는 가정보다 잔차가 약 5배 작습니다. chirp·스텝 조향·sine with dwell 각각만으로도 비슷한 값(앞 0.30–0.38 m)이 나옵니다. 즉 **캠페인 데이터로 식별 가능**합니다. rollout 격자 손실이 캠페인 데이터에서는 이전 계획의 약 10배(0.0 m에서 7.0, 0.3 m에서 8.5; 이전 계획은 0.66으로 0.3 m가 최소)이고 relax에 단조 증가합니다. 고속·큰 슬립 시작점(1초 지평에서 위치 오차가 큼)이 손실을 지배해서, 다른 항이 아직 덜 맞은 상태에서 지연을 더하면 손해로 보이는 것으로 짐작합니다(속도로 정규화한 손실이나, 격자를 다른 항을 맞춘 뒤에 평가하면 풀릴 것). 확인은 C2 몫입니다. (게임이 보고하는 슬립각이 relaxed 값인지는 캠페인 데이터에 같은 `direct`를 돌려 확인합니다.)
  - 속도 그립: 원 한계표 보정(`--limit-session`)이 마찰 배율과 속도 계수를 함께 움직여, 한계 횡가속은 맞추지만(오차 0.1 m/s² 안) 둘의 나눔이 치우칩니다. 큰 원 반경(50–100 m)은 한계표 기본 반경(8·12·20·35 m)에 아직 들어가지 않습니다.
  - 앞 구동 마찰(`mu_x_drive` 하한 0.7에 걸림), 바퀴 관성, 코스트 토크: 맞춤 식의 구조 문제로 보입니다.

- **이전 계획(sysid_map 105런, 0.45시간)과 비교:** 같은 정답·같은 맞춤으로 이전 `maneuvers.py` 계획도 합성해 맞췄습니다(`_ident/v1v2_oldplan`).
  - 캠페인이 나은 것: 최대 슬립각 +16 → +0.3 %, 뒤 브레이크 −20 → −2 %, 저속 뒤 토크 −18 → −6 %, 속도 10–30 m/s의 뒤 토크 −5 → −1 %, LSD +11 → +3 %, 구름저항 +6 → +3 %, 뒤 바퀴 관성 −84 → −62 %.
  - 이전 계획이 나은 것: **relaxation −9 %(캠페인은 0)과 속도 그립 +0.5 %(캠페인 +9 %).** 데이터가 모자라서가 아니라(직접 추정은 캠페인 데이터로 0.30–0.35 m), dynfit의 rollout 격자와 한계표 보정이 캠페인처럼 고속·한계 데이터가 많을 때 치우친다는 뜻입니다. 이 두 단계를 고치기 전까지 캠페인 맞춤에서는 relax를 직접 추정값으로, 속도 그립을 큰 원 한계(§5)로 따로 확인합니다.
  - 횡 최대 마찰은 이전 계획이 ±0.7 %, 캠페인이 −1…−2.4 %로 둘 다 작습니다.

## 8. 정답지로 실제 캠페인 채점하기

차의 평문 물리 파일(`content/cars/<차>/data/*.ini, *.lut`)을 정답지로 씁니다(`acdata.py`, docs/12 §5). 값은 저장소·문서·커밋에 넣지 않고 상대 오차만 봅니다.

```powershell
pixi run python apps/laplab/sysid_ident.py grade --model bridge/recordings/models/<car>_campaign.json `
    --car-dir <AC>/content/cars/<car>/data -o bridge/recordings/models/answerkey_<car>_campaign.json
```

채점 방법(지표만, 값은 출력하지 않음):

1. 캠페인 npz로 맞춘 모델(`dynfit.py <npz/...> --structured --limit-session <세션>`)과, 비교를 위해 이전 데이터만으로 맞춘 모델을 함께 넣어 `acdata.compare`의 상대 오차표를 냅니다. JSON 출력(정답지 값 포함)은 `bridge/recordings/models/`(git 제외)에만 둡니다.
2. 항목과 그 항목을 정하는 기동(§7의 묶음 빼기 결과로 확인):

| 정답지 항목 | 주로 정하는 기동 | 주의 |
|---|---|---|
| 질량, 앞 하중 비율 | 정지·저속 전부 (`steer_slow`) | 바퀴 하중 합 |
| 요 관성 Iz | `steer_chirp`, `steer_prbs`, `step_steer`, `sine_dwell` | 파일 값은 상자 공식 근사 |
| 타이어 최대 마찰(횡·종)과 하중 민감도 | `circle`, `circle_pedal`, `brake`, `launch` | 게임 그립은 온도·압력·캠버에도 달림 |
| 최대 슬립각 | `circle`, `ramp_steer` | |
| relaxation length | `steer_chirp`, `steer_prbs` | 적합은 다른 지연도 흡수 |
| 브레이크 토크 앞·뒤 | `brake`, `trail_brake` | |
| 모터 최대 토크 앞·뒤 | `launch`, `thr_step` | 기어비 1 가정 |
| 다운포스·공기저항 | 큰 반경 `circle`, `circle_stairs`, `coast`, `coast_circle` | 날개 표가 평문 폴더에 없으면 채점 불가 |

3. 판정: 캠페인 모델이 이전 모델보다 정답지에 가까워졌는지(항목별 오차 절댓값), 그리고 §7의 합성 회복 오차보다 크게 벗어난 항목(모델 구조의 한계나 게임 쪽 효과)을 따로 봅니다. gapeval(docs/03 §8)의 폐루프 지표와 함께 판단합니다.

## 9. 다른 차, 실차

- 차 id는 relay에서 받아 `meta.json`에 남깁니다. probe가 속도·반경·진폭을 정하므로 다른 AC 차도 같은 명령입니다. 세션 이름만 차마다 다르게 줍니다.
- 다단 변속 차는 지금 1단 고정 요청(`gear 1`, 이후 유지)입니다. 자동 변속 차는 `VehicleInfo.auto_shift`를 따르도록 기동의 기어 처리를 넓혀야 합니다(아직 안 함).
- 실차: 같은 카탈로그가 ISO·SAE 표준 시험(정상 원선회 ISO 4138, 스텝·램프 ISO 7401, 사인 스윕/PRBS 주파수 응답, sine with dwell FMVSS 126, 이중 차선 변경 ISO 3888-1, 선회 중 제동 ISO 7975, 리프트오프 ISO 9816, coast-down)에 대응합니다. 실차에는 바퀴 힘이 없으므로 곡선 coast-down 대신 직선 구간(`coast`)을 쓰고, 모터 토크(EV)로 구동력을 잡습니다.
- 액추에이터(조향 모터/EPS, 페달): 게임에는 변화율 한계가 없어 식별할 것이 없지만 실차에는 있습니다. `--act-probe`(계획 맨 앞에 조향 변화율·대역폭 probe: 변화율을 올려 가는 램프와 작은 chirp, 정지·주행·횡하중)와 `--act-profile` / `--act-steer-rate`(계단·PRBS 조향을 식별된 변화율 아래로 제한)가 있습니다. 둘 다 새 계획을 만들 때만 작용하고 기본 카탈로그와 실행 ID는 그대로입니다. 실차에서는 먼저 probe 세션으로 액추에이터를 식별(`actuator.py ident`)하고, 그 프로파일로 본 캠페인을 달려 계단·PRBS가 변화율 포화(비선형)에 걸리지 않게 합니다. docs/14_actuators.md.
