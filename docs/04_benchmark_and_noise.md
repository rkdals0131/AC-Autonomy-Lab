# 공통 벤치마크와 GT 노이즈 (`bench.py`, `noise.py`, `perception.py`)

지금까지 모든 주행기는 완벽한 GT로 달렸습니다. 위치·속도는 시뮬레이터 값 그대로였고, 경로는 주행 전에 트랙 JSON의 콘 좌표로 만들었습니다. 이 문서는 두 가지를 다룹니다.

- **GT 노이즈:** 주행기가 보는 값(위치추정)과 경로를 만드는 콘 맵(인지)에 현실적인 오차를 넣습니다. 설정과 seed로 재현됩니다.
- **공통 벤치마크("시험"):** 어떤 판단·제어 모듈이든(지금은 `path`, `trim`, `launch`, 다음은 MPC/MPCC, 모방·강화학습 정책, e2e 네트워크) 같은 종목·섭동·노이즈 조건에서 점수를 매깁니다.

```text
GT 상태 ─▶ NoisyEnv ─▶ 추정 상태 ──────────────────────────────▶ 주행기 ─▶ 명령 ─▶ 환경 (DynEnv / Kinematic)
   │                                                               ▲
   ├─▶ 콘 검출기 ─▶ 매퍼(추정 자세로 누적) ─▶ 추정 콘 맵 ─▶ 코스 피팅 ─▶ 경로
   │
   └─▶ 타이머·콘 접촉 판정 (항상 GT 상태와 GT 콘)
```

신경망의 몫이 커질수록 정책이 견뎌야 할 노이즈도 커집니다. 그래서 노이즈 모델은 모두 설정 가능하고, seed로 재현됩니다.

추정 상태와 주행기 사이에 들어가는 상태 추정기(지연 보상, 슬립각 추정)는 [07_state_estimation.md](07_state_estimation.md)에 있습니다. 후보에 `est=st`를 붙이면 됩니다.

## 1. 실행

```powershell
# 조건 목록과 suite
pixi run bench -- --list

# 합성 코스로 빠르게 (git에 없는 파일 불필요)
pixi run bench -- --suite smoke --seeds 2 --cand name=p,driver=path --event skidpad:skidpad_std:ksae --env dyn

# 베이스라인 (5장): 맞춘 모델, FSK Skidpad, KSAE 채점
pixi run bench -- --suite full --seeds 8 --workers 6 `
    --cand name=trim_rob1,driver=trim,params=bridge/recordings/laptune/dyn_robust1/best.json,transitions=clothoid `
    --cand name=path_n2,driver=path,params=bridge/recordings/laptune/skid_night2/best.json `
    --event skidpad:FSK-2026-Skidpad:ksae --env dyn:bridge/recordings/models/ucm_2016_dyn_v0.json `
    --out bridge/recordings/bench/baseline_skid_ksae
```

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--cand` | - | 후보: `name=..,driver=..,params=<json>,transitions=..,events=skidpad+accel,est=st` (여러 번; `est`는 07 문서) |
| `--candidates` | - | 후보 dict 목록 JSON 파일 |
| `--event` | `skidpad:skidpad_std:ksae` | `skidpad:<트랙>:<fs\|ksae\|laps4>`, `accel:<트랙>`, `circuit:<트랙>` (여러 번) |
| `--env` | `dyn` | `dyn:<모델 JSON>`(모델 없으면 합성 기본값), `kinematic` (여러 번) |
| `--suite` / `--only` | `smoke` | 조건 묶음, 또는 쉼표로 나열한 조건 이름 |
| `--conditions` | - | 추가 조건 JSON `{이름: {...}}` (suite에 더함) |
| `--seeds` | 5 | 확률 조건마다 반복 수 |
| `--seed0` | 0 | 첫 seed 번호 (seed 0..k−1로 튜닝한 후보를 처음 보는 노이즈로 확인할 때) |
| `--workers` | 4 | 프로세스 수 (최대 6). 작업 프로세스는 낮은 우선순위(below normal)로 돕니다. 같은 PC에서 게임이 돌 때는 3 이하를 씁니다(6이면 게임 프레임이 빠졌음) |
| `--out` | `bridge/recordings/bench/<시각>` | `results.json`(모든 주행), `REPORT.md` |

Python에서는 `bench.run_bench(candidates, events, envs, conditions, seeds, workers)`가 `{"meta", "rows", "summary"}`를 돌려주고, `bench.report_md(result)`가 보고서를 만듭니다.

## 2. 위치추정 노이즈 (`noise.py`)

`NoisyEnv(env, loc, privileged, slip_est, seed)`는 환경 인터페이스(`reset` / `step` / `release`)를 그대로 유지하는 래퍼입니다.

- `reset`과 `step`은 **참값**을 돌려주고, `observe(obs)`가 같은 프레임의 **추정값**을 돌려줍니다.
- `episode.run_episode`는 타이머에 `step`의 반환값을, 주행기에 `env.observe(obs)`를 넘깁니다(환경에 `observe`가 있을 때만). 그래서 노이즈가 계측·콘 판정을 속이지 않습니다.

노이즈 성분은 다음과 같습니다. 모두 에피소드마다 seed로 정해집니다.

| 성분 | 모델 | 무엇을 흉내 내나 |
| --- | --- | --- |
| 위치 | 축마다 백색잡음 + 1차 Gauss-Markov 바이어스(정상 표준편차, 상관시간 τ) | GNSS multipath, 오도메트리·SLAM의 천천히 흐르는 오차 |
| yaw | 백색잡음 + Gauss-Markov 바이어스(같은 τ) | 자세 추정 드리프트 |
| 속도 | 에피소드 동안 일정한 배율 오차 + 백색잡음 (vx, vy) | 바퀴 반경·오도메트리 보정 오차 |
| yaw rate | 일정한 바이어스 + 백색잡음 | 자이로 오프셋 |
| 지연 | `latency_s`보다 오래된 것 중 가장 새 추정값 | 추정·통신 지연 |
| 끊김 | 프레임마다 확률 `dropout_p`로 시작, 평균 `dropout_mean_frames` 프레임 (기하분포) 동안 마지막 값 유지 | 센서·추정기 프레임 누락 |

- 지연과 끊김 동안에도 주행기의 시계(`Obs.t`)는 현재 시각입니다. 제어기는 자기 시계로 돌고, 상태만 오래된 것입니다.
- 백색잡음만으로는 제어기가 평균을 내 버려 거의 영향이 없습니다. 한 바퀴 동안 천천히 흐르는 바이어스가 실제로 경로를 옮깁니다.

**수준 (`LOC_LEVELS`):** 아래 값은 측정값이 아니라 판단입니다. `high:pos+yaw`(그 성분만), `mid*2`(배율), dict(필드 덮어쓰기)로도 지정합니다.

| 수준 | 위치 백색 / 바이어스 (m) | yaw 백색 / 바이어스 (°) | τ (s) | 속도 배율 / 백색 | yaw rate 바이어스 / 백색 (°/s) | 지연 (s) | 끊김 확률 / 평균 길이 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `low` (RTK-GNSS + 전술급 INS) | 0.02 / 0.03 | 0.2 / 0.2 | 30 | 0.5 % / 0.02 m/s | 0.2 / 0.3 | 0.02 | 0 |
| `mid` (좋은 LiDAR 오도메트리·SLAM) | 0.05 / 0.10 | 0.5 / 0.5 | 20 | 1 % / 0.05 m/s | 0.5 / 0.6 | 0.04 | 0.5 % / 5 |
| `high` (드리프트가 있는 스택) | 0.10 / 0.25 | 1.0 / 1.5 | 10 | 2 % / 0.10 m/s | 1.0 / 1.2 | 0.08 | 2 % / 6 |

### 2.1 privileged 신호

`privileged=False`는 실제 차가 직접 재지 못하는 값을 지웁니다. 바퀴별 슬립각, 슬립 비, 바퀴 하중이 `None`이 됩니다. vy는 남깁니다(듀얼 안테나 GNSS + INS나 광학 센서로 잽니다). 대신 위 노이즈가 붙습니다.

`slip_est=True`는 슬립각을 단일 트랙(자전거) 모델 추정으로 채웁니다.

- α_f = δ − atan((vy + r·(L − p)) / vx), α_r = −atan((vy − r·p) / vx)
- δ는 조향 명령 × 최대 바퀴각(지연 모델 없음), p는 vy를 재는 점의 뒤축 기준 위치(DynEnv 모델의 `obs_vy_ref_m`)입니다.
- 추정은 그 프레임이 측정된 시각의 명령으로 계산합니다. 처음에는 지연된 vy·yaw rate에 현재 명령을 섞어 썼는데, `loc mid`에서 앞 슬립각 오차 RMS가 1.16°였습니다. 시각을 맞추자 0.63°가 됐습니다.
- 슬립 비는 바퀴 속도가 있어야 하므로 추정하지 않습니다(`None`).
- 맞춘 모델(ucm_2016 v0)의 KSAE Skidpad 주행에서, 노이즈가 없으면 앞 슬립각 추정 오차는 평균 +0.16°, RMS 0.44°, 뒤는 RMS 0.02°였습니다.

## 3. 콘 인지 노이즈 (`perception.py`)

```text
GT 콘 ─▶ ConeDetector.detect(참 자세) ─▶ 차 좌표계 검출 ─▶ ConeMapper.add(검출, 추정 자세) ─▶ 추정 콘 맵
                                                                                              │
                         SkidpadCourse / AccelCourse ◀── CourseEstimator.build(추정 맵) ◀──────┘
```

- **검출기:** 센서는 뒤축 앞 1.6 m에 있습니다. 거리 한계와 시야각 안의 콘을 봅니다.
  - 위치 잡음은 거리·방위각 좌표에 넣습니다. 거리 잡음은 σ_r0 + k·거리로 커집니다.
  - 놓칠 확률은 가까이 `p_miss_near`에서 거리 제곱에 비례해 최대 거리의 `p_miss_far`까지 커집니다.
  - 오검출: 프레임마다 Poisson 개수만큼 시야 안 아무 곳에, 그리고 코스 근처에 고정된 가짜 물체(`ghosts`, 표지판·사람 같은 것)를 콘처럼 봅니다.
  - 색 혼동: 확률 `p_color`로 다른 색 라벨이 붙습니다. 지금의 코스 피팅은 색을 쓰지 않고 기하만 써서, 색 혼동은 아직 결과에 영향이 없습니다.
- **매퍼:** 검출을 **추정** 자세로 세계 좌표에 놓고, 0.6 m 안의 가장 가까운 콘에 묶어 평균을 냅니다. 3번 이상 보인 것만 콘으로 셉니다(무작위 오검출 대부분이 여기서 빠짐). 위치추정 오차가 실제 차에서처럼 맵에 들어갑니다.
- **수준 (`PERC_LEVELS`):**

| 수준 | 거리 (m) | 시야 (°) | 거리 잡음 σ (m) | 방위 잡음 (°) | 놓침 가까이 / 최대 거리 | 오검출 (/프레임) | 고정 가짜 물체 | 색 혼동 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `perfect` | 60 | 360 | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| `low` (360°에 가까운 LiDAR + 카메라) | 30 | 180 | 0.02 + 0.002·r | 0.2 | 2 % / 20 % | 0.05 | 0 | 0 |
| `mid` (전방 LiDAR 120°) | 25 | 120 | 0.05 + 0.004·r | 0.5 | 5 % / 40 % | 0.3 | 2 | 3 % |
| `high` (카메라만, 성능 저하) | 20 | 90 | 0.08 + 0.01·r | 1.0 | 10 % / 60 % | 1.0 | 5 | 8 % |

검출 주기는 모두 10 Hz입니다.

### 3.1 맵을 만드는 시점 (protocol)

| protocol | 내용 |
| --- | --- |
| `static` (기본) | 출발 자세에 1초 서서 봅니다. 그 맵으로 코스를 한 번 맞추고 끝까지 씁니다. 출발 위치에서 보이는 것이 전부라 가장 엄격합니다. |
| `survey` | 계측 주행 전에 GT 경로를 5 m/s로 따라가며 맵을 만듭니다(느린 첫 바퀴나 센서를 든 트랙 워크). 자세는 위치추정 노이즈를 거칩니다. |
| `online` | `static`으로 시작하고, 주행 중에도 계속 맵을 만들며 1초마다 코스를 다시 맞춥니다. 주행기의 경로(경로 + 속도 프로파일)를 그 자리에서 바꿉니다(`OnlineRefit`). `set_path`가 있는 주행기에는 새 지도의 코스도 넘깁니다(`set_path(path, course)`; MPC 코리도가 새 콘 지도를 씀). 인자를 하나만 받는 `set_path`에는 경로만 넘깁니다. |

- 위치추정 바이어스는 맵 만들기와 주행에서 같은 과정이 이어집니다. 출발 직전 맵을 만들 때의 바이어스가 주행 시작의 바이어스입니다. 그래서 바이어스가 일정하면 맵과 자세가 같이 틀려 상대 오차가 상쇄되고, 주행 중 바이어스가 흐른 만큼만 경로가 어긋납니다.
- 출발 자세는 GT입니다(사람이 차를 세움). 주행기는 추정 맵에서 만든 경로를 따르므로, 출발 순간부터 맵 오차만큼 경로와 어긋나 있을 수 있습니다.

### 3.2 추정 맵에서 코스 만들기

팀이 아는 것으로 쓰는 정보는 규정 치수(템플릿)와, 교차점 기준 출발·결승 게이트 위치뿐입니다. GT 콘 좌표는 쓰지 않습니다.

- **Skidpad:**
  1. 차의 추정 자세 앞쪽에서 두 원 템플릿(FS 규정: 중심 간 18.25 m, 안쪽 반경 7.625 m, 바깥 10.625 m)을 격자 탐색으로 놓습니다. 교차점까지 거리 3–45 m, 횡오프셋 ±4 m, 회전 ±20°입니다.
  2. 각 콘을 네 고리(두 원의 안·바깥) 중 가장 가까운 고리에 배정하고, 고리에서 0.5 m 넘게 떨어진 콘은 버립니다.
  3. 원마다 Gauss-Newton으로 중심을 맞춥니다(`SkidpadGeometry.from_json`과 같은 목적함수: 고리별 반경 분산).
  4. 안쪽 반경은 안쪽 콘 중 가장 먼 것, 바깥 반경은 바깥 콘 중 가장 가까운 것입니다(`from_json`과 같음). 잡음이 있으면 차선이 좁아 보여 경로가 바깥으로 갑니다(보수적).
  - 맵이 콘마다 공분산을 주면(`ConeMapper.cone_cov`, 인지 코스의 정적·온라인 맞춤이 씀) 3·4단계가 바뀝니다. 중심 맞춤은 각 콘을 반경 방향 σ로 가중하고, 반경은 경험적 베이즈로 고리의 가중 평균 쪽으로 당깁니다(콘 i를 s²/(s²+σᵢ²)만큼, s²는 고리의 실제 퍼짐 = 관측 퍼짐 − 콘 잡음 분산). 그러면 고리의 맨 끝 콘(코스 경계)이 가장 잡음이 큰 콘이 되지 않습니다. 잡음 있는 반경 N개의 최대값은 완전한 원에서도 약 2σ 바깥에 있습니다. 고리에서 자기 잡음 + 퍼짐의 3σ 넘게 떨어진 콘(연관 게이트에서 갈라진 트랙, 떠돌이 검출)은 평균과 퍼짐 계산에서 빠지고 같은 방식으로 당겨집니다.
  - 콘의 공분산은 검출 흩어짐 / 검출 수 + (2 cm)²입니다. 흩어짐에는 모든 맵 콘의 흩어짐을 검출 5개 값어치의 사전분포로 섞습니다. 검출이 몇 개뿐인 콘(게이트에서 갈라진 트랙)은 자기 흩어짐이 게이트에 잘려 작게 보이기 때문입니다.
  - `from_json`은 고정 거리 창으로 고리를 고르는데, 표준 배치에서는 다른 원의 안쪽 콘이 바깥 창에 들어옵니다. 가장 가까운 고리 배정으로 이를 피합니다. `perfect` 인지에서 합성 표준 배치는 GT와 정확히 같고, FSK 2026 Skidpad는 중심 0.05 m, 경로 반경 +0.02 m 차이가 납니다(FSK JSON에는 고리 밖 콘이 섞여 있어 `from_json`의 중심이 조금 끌려갑니다).
- **Acceleration:** 출발 추정 자세 좌표계에서 콘을 좌우로 나누고, 줄마다 잘라낸 최소제곱 직선(0.3 m 넘게 벗어난 점 제외)을 맞춥니다. 차선 중심은 두 직선의 평균이고, 한 줄만 보이면 규정 반폭(1.5 m)만큼 옮깁니다. 출발선은 출발 거리(차 앞끝 + 0.30 m)에 둡니다.
- 닫힌 트랙(circuit)은 아직 추정 맵을 지원하지 않습니다(GT 맵으로만 달림).

## 4. 벤치마크 (`bench.py`)

한 번의 주행은 후보 × 종목 × 환경 × 조건 × seed입니다.

- **후보 (`Candidate`):** 주행기 팩토리 + 파라미터 + 자기 경로 계획 옵션(`transitions`).
  - `driver`: `path`, `trim`, `launch`, `course`(코스가 고름), 또는 `module:attr`(`apps/laplab`이 경로에 있음).
  - 팩토리 형식은 `factory(path, vehicle, params, course=course) -> driver`입니다(`course` 인자는 받을 때만 넘김).
  - 주행기는 `reset()`과 `act(obs) -> Command`만 있으면 됩니다. `stop_mode`와 `predicted_time()`이 없으면 하니스가 채웁니다(계측이 끝나면 정책의 조향을 유지하고 제동).
  - MPC, 모방·강화학습 정책, e2e 네트워크는 이런 팩토리로 붙습니다. `privileged` 꺼진 조건에서는 바퀴 신호를 받지 못하므로, 그 신호 없이도 동작해야 점수가 나옵니다.
- **종목:** `skidpad`(채점 `fs`/`ksae`/`laps4`; 2026-12-04 이전 결과의 `ksae`는 지금의 `laps4`, docs/03 4장), `accel`, `circuit`. 인지 조건은 skidpad와 accel에만 적용됩니다.
- **환경:** `dyn`(맞춘 모델, `robust.py`의 모델 섭동 적용), `kinematic`(전체 그립 배율과 출발 자세 섭동만; 앞뒤 그립 균형·지연 섭동은 `n/a`).
- **조건 (`CONDITIONS`, dict 하나):** `model`(robust.SCENARIOS 이름), `loc`, `perc`, `protocol`, `privileged`, `slip_est`. 묶음은 다음과 같습니다.

| 묶음 (`group`) | 조건 |
| --- | --- |
| `nominal` | 섭동·노이즈 없음 |
| `model` | `robust.py`의 11개: 그립 ×0.95/×1.05(전체·앞·뒤), 지연 +1 프레임, 출발 ±0.1 m, ±1° |
| `loc` | `loc low` / `loc mid` / `loc high` |
| `loc_part` | `loc high:<성분>`: high 수준에서 한 성분만 (pos, yaw, speed, yaw_rate, latency, dropout) |
| `priv` | `no wheel signals`, `no wheel signals + slip est` |
| `perc` | `perc perfect` / `low` / `mid` / `high` (static) |
| `perc_proto` | `perc mid/high` × `survey` / `online` |
| `real` | `real low/mid/high`: 같은 수준의 위치추정 + 인지(online) + 바퀴 신호 없음 + 슬립각 추정. `real mid`에 그립 ×0.95, 지연 +1 프레임을 더한 것, vy 측정이 없는 것(`real mid + no vy`) |
| `latency` | `latency 1f` … `latency 8f`: 센서 지연만, 60 Hz 프레임 수가 정확하게. `latency 3/5/8f + no wheel signals + slip est` |

- suite: `smoke`(4개), `standard`(24개), `noise`(위치추정만 10개), `perception`(인지만 9개), `latency`(9개), `estimator`(추정기 비교용 27개), `full`(전부 48개).
- 지연만 있는 조건은 확률 요소가 없어 seed와 상관없이 한 번만 달립니다.
- **seed:** 확률 조건만 `--seeds`번 달립니다. seed는 조건·종목·번호로 정하고 후보와는 무관합니다. 모든 후보가 같은 노이즈를 받습니다(common random numbers). 비교의 분산이 줄어듭니다.
- **점수:** 각 종목 자체의 비용(시간 + 콘 페널티, DNF는 1000 + 1000 × 못 간 비율)입니다. 추정 맵에서 코스를 못 만들면 2000입니다.
- **집계:** 조건별(seed 평균, 최악, DNF, 콘 수), 묶음별, 전체(평균, 최악, DNF 비율, CVaR20 = 가장 나쁜 20 % 주행의 평균, 완주만의 평균). 지도 오차(Skidpad 중심·경로 반경, Accel heading·결승선 횡오차)와 위치추정 오차도 함께 남깁니다.

## 5. 베이스라인 결과

2026-12-03, DynEnv(ucm_2016 v0 맞춘 모델), `full` suite(36개 조건), 확률 조건은 seed 8개, 6 프로세스. Skidpad 570회 약 12분, Acceleration 380회 약 2분이 걸렸습니다. 보고서는 `bridge/recordings/bench/baseline_skid_ksae/`, `baseline_accel/`, `sweep_latency/`(git 제외)에 있습니다.

| 후보 | 주행기 | 파라미터 (게임/모델에서 튜닝한 세션) | 경로 |
| --- | --- | --- | --- |
| `path_n2` | `path` | `skid_night2` (게임, FS 채점) | `tangent` |
| `trim_cl1` | `trim` | `ksae_cl1` (게임, KSAE 채점) | `clothoid` |
| `trim_rob1` | `trim` | `dyn_robust1` (DynEnv, 모델 섭동에 강건 튜닝) | `clothoid` |
| `launch_n1` | `launch` | `launch_night1` (게임, 20 m 발진) | - |
| `launch_def` | `launch` | 기본값 | - |

### 5.1 KSAE Skidpad (FSK 2026 Skidpad, `ksae` 채점)

| 후보 | nominal | 완주 평균 | DNF 비율 | CVaR20 | 주행당 콘 |
| --- | --- | --- | --- | --- | --- |
| `path_n2` | 20.984 | 21.457 | 15 % (28/190) | 1270 | 3.1 |
| `trim_cl1` | 21.136 (콘 7) | 21.354 | 10 % (20/190) | 970 | 6.5 |
| `trim_rob1` | 20.111 | 20.855 | 21 % (40/190) | 1609 | 5.3 |

조건별 결과입니다(seed 평균 비용, 괄호는 DNF 수, c는 주행당 콘 수).

| 조건 | `path_n2` | `trim_cl1` | `trim_rob1` |
| --- | --- | --- | --- |
| nominal | 20.984 c0 | 21.136 c7 | 20.111 c0 |
| 모델 섭동 11개 (평균) | 21.543 | 21.148 | 20.130 |
| grip ×0.95 | 24.456 c17 | 20.991 c1 | 20.628 c0 |
| `loc low` | 21.038 c0 | 20.437 c0 | 20.290 c0.1 |
| `loc mid` | 21.961 c5 | 21.151 c3.8 | 21.235 c4.2 |
| `loc high` | DNF 8/8 | DNF 7/8 | DNF 6/8 |
| `loc high:pos` (바이어스 0.25 m) | 22.027 c6.5 | 21.273 c7.9 | 21.884 c13.8 |
| `loc high:yaw` / `speed` / `yaw_rate` / `dropout` | ≤ 21.16 c0 | ≤ 21.20 c≤7.4 | ≤ 20.36 c≤1.6 |
| `loc high:latency` (0.08 s) | DNF 8/8 | 24.523 c25 | DNF 8/8 |
| `no wheel signals` | 20.984 c0 | DNF | DNF |
| `no wheel signals + slip est` | 20.984 c0 | 21.003 c6 | 20.109 c0 |
| `perc perfect` | 21.006 c0 | 21.029 c6 | 20.047 c0 |
| `perc mid` (static) | 21.053 c0 | 20.881 c4.4 | 20.198 c0 |
| `perc high` (static) | 21.542 c3 | 21.478 c8.2 | 20.624 c2 |
| `perc high survey` / `online` | 21.134 c0 / 21.191 c0.8 | 20.495 c0.4 / 20.845 c3.6 | 20.597 c0 / 20.406 c0 |
| `real low` | 21.052 c0 | 20.455 c0 | 20.235 c0.4 |
| `real mid` | 22.166 c5.2 | 255.7 (1/8) | 795.9 (4/8) |
| `real mid + grip x0.95` | 774.3 (4/8) | 491.2 (2/8) | 1722 (8/8) |
| `real high` | DNF 8/8 | DNF 7/8 | DNF 7/8 |

맵 오차(Skidpad, seed 평균): 중심 오차 `perc perfect` 0.049 m(피팅 방법 차이, 3.2절), `low` 0.048, `mid` 0.075, `high` 0.349 m(static) / 0.073 m(survey). 경로 반경 오차는 0.02–0.17 m로 모두 바깥쪽(보수적)입니다. `real high`(online, 위치추정 high 포함)는 중심 오차 1.48 m였습니다.

**지연 스윕** (위치추정에서 지연만, seed 4개; 60 Hz라 지연은 프레임 단위로 반올림됩니다):

| 지연 (s) | 프레임 | `path_n2` | `trim_cl1` | `trim_rob1` |
| --- | --- | --- | --- | --- |
| 0 | 0 | 20.984 c0 | 21.136 c7 | 20.111 c0 |
| 0.02, 0.03 | 2 | 21.006 c0 | 20.419 c0 | 20.254 c0 |
| 0.04, 0.05 | 3 | 21.076 c0 | 20.583 c0 | 20.334 c0 |
| 0.06 | 4 | 22.920 c11 | 22.118 c10 | DNF 4/4 |
| 0.07, 0.08 | 5 | DNF 4/4 | 24.523 c25 | DNF 4/4 |

추정기(`est=st`)를 붙이면 이 절벽이 없어집니다. 24프레임(400 ms)까지 세 후보 모두 DNF가 없습니다. `real mid`의 DNF도 0이 됩니다(07 문서 4절).

같은 위치추정에서 지연만 0으로 하면: `loc high` → `path_n2` 22.461 c7.2, `trim_cl1` 1/4 DNF, `trim_rob1` 22.450 c15(DNF 없음). 위치 바이어스 0.5 m(τ 10 s)만 넣으면 DNF 없이 콘 16–20개(+2–2.5초)입니다.

### 5.2 Acceleration (ACL Proving Ground `all`, 75 m)

| 조건 | `launch_n1` | `launch_def` |
| --- | --- | --- |
| nominal | 4.323 | 4.322 |
| 모델 섭동 11개 | 4.321–4.328 | 4.320–4.327 |
| `loc high` (지연·바이어스 포함) | 11.092 c3.4 | 8.344 c2.0 |
| `loc high` 성분 하나씩 | ≤ 4.328 c0 | ≤ 4.328 c0 |
| `perc high` (static) | 8.073 c1.9 | 8.072 c1.9 |
| `perc high survey` / `online` | 4.323 / 4.325 | 4.322 / 4.323 |
| `real mid` | 4.326 | 4.325 |
| `real high` | 185.9 (1/8 DNF) | 348.1 (2/8 DNF) |

맵 오차(Accel, static): 차선 heading 오차 `low` 0.045°, `mid` 0.12°, `high` 0.53° → 결승선에서 횡오차 0.05 / 0.14 / 0.63 m. `survey`는 `high`에서도 0.03°였습니다.

### 5.3 무엇이 먼저 무너지나

1. **trim 주행기는 슬립각 없이 달리지 못합니다.** `no wheel signals`에서 `trim_cl1`, `trim_rob1` 모두 차선 이탈(DNF)입니다. 앞 슬립각이 늘 0이라 `alpha_cap`을 넘지 못하고, 속도를 낮추지도, 조향 추가를 막지도 못해 바깥으로 밀려납니다. 단일 트랙 슬립각 추정(`slip est`)을 넣으면 nominal과 같습니다(20.109 vs 20.111). `path`는 바퀴 신호를 쓰지 않아 영향이 없습니다. 실제 차에서는 vy 측정(INS)과 이 추정이 trim의 전제 조건입니다.
2. **위치추정에서는 지연이 가장 먼저 무너뜨립니다.** 모델 자체의 조향 지연 2프레임에 지연이 3프레임(0.05 s)까지는 거의 영향이 없고, 4프레임(0.067 s)부터 콘을 10개 넘게 치거나 DNF입니다. `loc high`의 DNF는 거의 전부 지연(0.08 s) 때문입니다. 이 표의 주행기는 지연 보상이 없습니다. 지연 보상 추정기를 붙인 결과는 07 문서에 있습니다(DNF 비율 27–41 % → 1–2 %).
3. **위치 바이어스는 DNF가 아니라 콘을 만듭니다.** 0.25 m에서 주행당 6–14개, 0.5 m에서 16–20개입니다. yaw 바이어스(1.5°), 속도 배율(2 %), yaw rate 바이어스, 끊김(2 %)은 거의 영향이 없습니다.
4. **Skidpad 인지 오차는 생각보다 덜 해롭습니다.** `perc high` static(중심 오차 0.35 m)에서도 DNF는 없고 콘이 2–3개 늘었습니다. 중심 오차 0.07 m 이하(`perfect`–`mid`)는 콘을 늘리지 않습니다. 맵 오차가 차선을 좁게 보이게 해 경로가 바깥으로 가는 방향이라 안쪽 콘에서는 멀어집니다. `survey`나 `online`은 `high`의 콘을 거의 없앱니다.
5. **Acceleration은 인지의 heading 오차가 지배합니다.** 출발 자세에서 20 m·90°만 보이면 75 m 끝에서 0.6 m 어긋나 콘 2개(+4초)입니다. 주행 중 다시 맞추면(`online`) 사라집니다. 발진 튜닝(`launch_n1`)은 이 모델에서 기본값과 차이가 없습니다(4.323 vs 4.322초).
6. **모델 섭동에 강건하게 튜닝한 것이 센서 노이즈 강건성은 아닙니다.** `trim_rob1`은 nominal과 모델 섭동에서 가장 빠르고 콘이 없지만(20.13초), `real mid`에서 4/8, `real mid + grip x0.95`에서 8/8 DNF로 가장 약했습니다. 가장 작은 반경(`line` 0.93)이라 여유가 적습니다. `path_n2`는 `real mid`에서 DNF가 없습니다.
7. `trim_cl1`은 이 모델에서 nominal부터 콘 7개를 칩니다(게임에서는 0개). 게임 튜닝 결과가 모델에서 그대로 재현되지 않는 예입니다.

## 6. 확인된 것과 한계

- **확인한 것:** bench의 nominal은 `robust.py`의 nominal과 같은 값입니다(`dyn_robust1` 20.1148초, `ksae_cl1` 21.1362초). `perc perfect`는 합성 표준 배치에서 GT 코스와 정확히 같습니다. 테스트(`tests/python/test_bench_noise.py`)는 합성 데이터만 씁니다.
- 노이즈 수준은 측정값이 아니라 판단입니다. 실제 센서·추정기 기록이 생기면 그 통계로 바꿔야 합니다.
- `privileged=False`에서도 vy는 남깁니다(INS 가정). vy가 없는 스택이면 슬립각 추정도 할 수 없습니다.
- 위치 오차 통계 `loc_pos_rms_m`은 지연으로 생긴 거리(속도 × 지연)를 포함합니다. 추정기 자체의 오차는 `loc_est_rms_m`입니다.
- 지연만 있는 조건은 확률 요소가 없는데도 seed 수만큼 반복합니다(결과는 같음).
- 색 혼동은 모델에 있지만 코스 피팅이 색을 쓰지 않아 아직 영향이 없습니다.
- 닫힌 트랙(circuit)은 추정 맵을 지원하지 않습니다. 위치추정 노이즈와 모델 섭동만 적용됩니다.
- 출발 자세는 GT입니다. 맵은 1초 정지 관찰(static)로 시작합니다.
- 베이스라인은 DynEnv에서만 돌렸습니다. `kinematic` 환경은 지원하고 테스트하지만 베이스라인에는 넣지 않았습니다. 게임에서는 아직 돌리지 않았습니다.
- 5장의 결과는 추정기 없이 달린 것입니다. 지연 보상 추정기(`estimator.py`)로 지연 절벽은 없어졌습니다(07 문서). 위치 바이어스가 만드는 콘은 추정기로도 남습니다.

## 7. 공용 하니스: 후보 주행, 그림자 주행기, 프레임 기록, 게임 잠금

MPC·학습 정책 작업이 같은 도구로 재고 기록하도록 맞춘 부분입니다(2026-12-03).

- **주행기 팩토리:** `factory(path, vehicle, params, course=None) -> driver`. `module:attr` 호출 대상은 `(path, vehicle, params)`만 받아도 됩니다. 후보의 `model=<경로>`는 `model` 키워드를 받는 팩토리에만 넘깁니다(ONNX 정책 등). 받지 않으면 오류입니다.
- **관측 출처 확인:** 주행기가 `obs_source` 속성(`estimator:<spec>`, 09 문서)을 가지면, 후보의 `est=`가 같은 추정기 설정이어야 합니다. 다르면 `bench.ObsSourceMismatch`로 거부합니다(`est` 없음 = `estimator:none`).
- **추정기 지연 지정 (`est_delay=<프레임>`):** 후보마다 추정기의 작동기 지연(조향·페달)을 모델 JSON의 `delay_frames` 대신 정합니다. 예: `est=st,est_delay=1`. 모델의 `delay_frames`(2)는 플랜트 전체를 묶은 유효값이고, 게임에서 잰 전송 지연은 1프레임입니다(07 문서 7절). 추정기 옵션 `act=<프레임>`과 같으며, 후보(결과 meta)와 각 행의 `est`(d_steer, d_pedal)에 남습니다. `obs_source`를 선언한 주행기는 이 지연까지 포함한 설정이 맞아야 합니다.
- **주행기 요약:** 주행기에 `summary()`가 있으면(예: `mpc.driver.MpcDriver`의 계산 시간·대체 비율) bench·robust·drive.py 결과 행에 `driver`로 들어갑니다. 래퍼(추정기, PolicyAdapter, OnlineRefit, 그림자 래퍼) 안쪽의 주행기를 찾아 부릅니다(`bench.driver_summary`). drive.py는 그림자의 요약도 `shadow_driver`로 남깁니다.
- **같은 주행기 스택:** `bench.driver_stack(후보, ...)`이 팩토리 → `PolicyAdapter`(필요할 때) → 추정기(`EstimatedDriver`, 공칭 모델)를 쌓습니다. `bench.py`, `robust.py --cand`, `drive.py`가 모두 이것을 써서, 같은 후보면 bench nominal과 robust nominal이 같은 값입니다(테스트에서 비용이 소수 9자리까지 같음).
- **`robust.py --cand`:** 코스 자체 주행기 대신 bench 후보 하나를 12개 시나리오로 돌립니다.
  ```powershell
  pixi run python apps/laplab/robust.py --cand "name=mpc,driver=mpc.driver:make,est=st,params=<json>" --dyn-model <model.json> --track acl_proving_ground-all --event circuit
  ```
  Python에서는 `robust.check(None, model, course_kw, names, cand=후보)`입니다.
- **코리도 (`course.corridor(path)`):** `Corridor(s, left, right)`. 경로 자신의 점(`s = path.s`)마다 경로에서 콘 선까지의 부호 있는 횡거리(m, + 왼쪽)입니다. 콘 중심 기준이라 차 반폭·콘 반경·여유는 쓰는 쪽이 뺍니다. `Corridor.at(s)`가 보간합니다(순환 코스는 감김).
  - 순환 코스: 콘 선에서 경로 오프셋을 뺍니다. 슬라롬 콘은 경로가 지나는 쪽의 경계가 됩니다.
  - Skidpad: 경로 법선을 따라 차선(원 고리, 진입·탈출 차선, 교차 부근의 합집합) 경계까지 잰 거리입니다. 채점의 `inside_lanes`와 같은 영역입니다.
  - Accel: 차선 반폭에서 경로의 축 오프셋을 뺍니다.
- **프레임 기록 (`frames.py`, `run_episode(..., recorder=...)`):** 명령을 계산하는 매 프레임(60 Hz) `recorder.on_frame(t, obs_true, obs_seen, cmd, shadows, driver_log)`를 부릅니다. 선택 훅: `on_episode_start(start_pose)`, `on_phase("stop")`(계측이 끝난 뒤 정지 구간도 기록), `on_episode_end(result)`, `on_episode_abort(reason)`.
  - `FrameRecorder(name, meta)`는 `bridge/recordings/frames/<name>/`(git 제외)에 `meta.json`과 에피소드마다 `ep0000.npz`를 씁니다. 배열은 시각, 구간(0 계측 / 1 정지), 참·관측 상태(x, y, yaw, vx, vy, yaw rate), 바퀴 신호, 실행 명령, 그림자마다 `shadow__<이름>`, 숫자 로그마다 `log__<키>`입니다. meta에는 후보, 그림자, 환경, 모델, 조건, seed, 계약 버전과 에피소드별 결과·그림자 일치도(조향·페달 RMSE)가 들어갑니다.
- **`drive.py`:** 어떤 후보든 DynEnv·kinematic·게임에서 N번 달립니다. 그림자 주행기는 같은 관측을 받지만 명령은 기록만 합니다.
  ```powershell
  pixi run python apps/laplab/drive.py --env dyn:<model.json> --event circuit:acl_proving_ground-all --episodes 3 --cand "name=trim,driver=trim,params=<json>" --shadow "name=path,driver=path,params=<json>" --record endu_trim_vs_path
  pixi run python apps/laplab/drive.py --env ros --event skidpad:acl_proving_ground-all:ksae --cand "name=C,driver=trim,params=<C.json>,transitions=clothoid" --shadow "name=mpc,driver=mpc.driver:make,est=st" --est-model <model.json> --agent g1
  ```
  - 오프라인 `--cond`는 인지 조건을 뺀 bench 조건(모델 섭동, 위치추정 노이즈, 바퀴 신호 유무)입니다.
  - **그림자의 추정기:** 주행기와 같은 `est=`인 그림자는 주행기의 추정기를 함께 씁니다(추정값 하나). 다른 `est=`인 그림자는 자기 추정기를 갖지만, 자기 명령이 아니라 **실행된 명령**을 커밋합니다(`EstimatedDriver(external_commit=True)` + `commit_executed`). 그래서 지연 보상이 실제 차의 움직임을 예측합니다. 안쪽 주행기에 자기 `commit_executed`가 있으면(자체 추정기를 가진 MPC) 그쪽에도 실행된 명령을 넘깁니다. 기존 `EstimatedDriver` 사용처는 그대로입니다(기본은 자기 명령 커밋).
  - 그림자가 예외를 내면 그 프레임은 NaN으로 남고 주행은 계속됩니다(`shadow_errors`).
  - 게임 경로: relay가 아무것도 보내지 않으면(02:47의 구독자 정지) ROS 노드를 새로 만들어 다시 기다립니다(`--retries`). 주행 중 프레임은 오는데 시뮬 시계가 `--stale-frames` 프레임 넘게 멈추거나, `--stale-s` 동안 프레임이 없으면 에피소드를 끊고 env를 새로 만든 뒤 다시 달립니다. 사람이 개입하면 멈춥니다(종료 코드 2).
  - **명령 먼저, 그림자는 나중:** `ShadowedDriver.act`는 주행기 명령만 계산해 바로 돌려줍니다. 그 프레임의 그림자는 명령을 보낸 직후에 돕니다(`AcRosEnv.after_send` 훅, 다음 프레임을 기다리는 동안). 그래서 무거운 그림자(MPC, 프레임당 약 4~5 ms)가 실행 명령의 지연에 더해지지 않습니다. 오프라인 env에는 훅이 없어서, 기록기가 그림자를 읽을 때(이제 `env.step` 뒤) 또는 다음 `act` 때 돕니다. 프레임 기록 내용은 그대로이고, 로그에 `shadow_ms`(그 프레임 그림자 전체)와 `sh_<이름>_wall_ms`가 더해집니다. 결과 행에는 에피소드별 `shadow_ms`(mean / p95 / max)가 들어갑니다.
- **게임 잠금 (`gamelock.py`):** `bridge/recordings/.game.lock`(PID, 에이전트 이름, 시작 시각, 명령줄, 프로세스 생성 시각). `drive.py --env ros`와 `tune.py --env ros`는 살아 있는 PID가 잠금을 쥐고 있으면 시작하지 않고(종료 코드 3), 끝나면 지웁니다(예외·정상 종료 모두). 강제 종료로 남은 파일은 PID가 죽었으면 다음 실행이 넘겨받습니다. `maneuvers.py --env ros`와 `latency.py`(`--analyse` 제외)도 같은 잠금을 잡습니다(`--agent`로 이름, 2026-12-03). 그 밖에 DriveControl을 무장하는 스크립트는 `with GameLock("이름"):`으로 감쌉니다.
