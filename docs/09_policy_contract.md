# 주행 정책 계약 `ac-drive-policy` v4 (`apps/laplab/policy/`)

2026-12-03에 정한 규격입니다. 학습 쪽(데이터 수집, BC·DAgger, 내보내기)과 쓰는 쪽(벤치, 섀도, 게임 주행)이 따로 일할 수 있도록 먼저 고정합니다. 자매 프로젝트 ETS2의 계약 C2(`docs/38_policy_contract.md`, `apps/learn/contract.py`)에서 문서를 먼저 쓰는 방식, 한 곳에서 정의하는 `contract.py`, 버전 올림과 불일치 거절, 섀도 기록과 일치 수를 가져왔습니다. 따로 쓰는 `.venv`, 이산·마스크 행동, ONNX를 저장소에 넣는 것은 가져오지 않았습니다.

- 규격을 바꾸려면 **이 문서를 먼저 고치고**, `apps/laplab/policy/contract.py`를 고치고, `CONTRACT_VERSION`을 올립니다.
- 관측, 행동, 시간 간격, ONNX 이름·모양, 정규화 방식 중 **무엇이든** 바뀌면 버전을 올립니다. 숫자 하나(예: 미리보기 거리 하나)도 마찬가지입니다.
- 버전이 다른 모델과 데이터셋은 **거절합니다.** 변환하거나 맞춰 쓰지 않습니다.
- **v2 (2026-12-03, 11절).** 관측은 v1과 같고, 행동에 정책 쪽 조향 변화율 제한(`act_steer_rate`)이 붙었습니다. 읽을 수 있는 버전은 `SUPPORTED_VERSIONS` = (1, 2)입니다. v1 모델은 제한 없이 그대로 돌고, v1 데이터셋은 v2 학습에 그대로 씁니다. 배포 쪽이 버전이나 차의 제한값을 밝히면(4절, 7절) 다른 모델은 `obs_source`처럼 거절합니다.
- **v3 (2026-12-04, 12절).** v2에 **측정한(실제로 적용된) 조향각과 그 변화율** 두 칸을 관측 끝(74, 75)에 더했습니다(`float32` 76칸). 실차에서는 조향 엔코더입니다([16_sim2real.md](16_sim2real.md) 센서 목록). 읽을 수 있는 버전은 (1, 2, 3)입니다. v1/v2 모델은 74칸으로 그대로 돌고, 데이터셋은 같은 버전의 모델만 만듭니다(v2 데이터셋 → v2 모델). 섞지 않습니다.
- **v4 (2026-12-05, 13절).** v3에 **바퀴 슬립비 4칸**(휠속도로 잰 값)과 **차체 상태의 짧은 이력 12칸**(6·12·24프레임 전의 vy, r, ax, ay)을 관측 끝(76–91)에 더했습니다(`float32` 92칸). 특권 증류(docs/10 16절)의 학생이 미끄러짐과 그립을 이력으로 알아채게 하려는 것입니다. 읽을 수 있는 버전은 (1, 2, 3, 4)입니다. v3 모델은 앞 76칸, v1/v2 모델은 앞 74칸으로 그대로 돌고, v3와 v4 데이터셋은 섞지 않습니다.

## 1. 정책이 하는 일

- 60 Hz, 시뮬레이션 프레임마다 한 번 결정합니다(`DT` = 1/60 s).
- 출력은 연속값 두 개, 조향과 종방향 `[steer, long]`입니다. 기어는 규칙(`PathDriver`와 같음)이 정합니다.
- 경로(`course.path(params)`)와 코리도(`course.corridor(path)`)는 코스가 줍니다. 정책은 경로를 따라가는 방법과 속도를 정합니다. 경로 계획은 하지 않습니다.
- 채점 구간이 끝나면(`stop_mode`) 정책의 조향을 쓰고 스로틀 0, 브레이크 0.6 이상으로 섭니다.

## 2. 관측은 언제나 추정기의 출력

정책이 보는 상태는 **언제나 상태 추정기(`estimator.py`)의 출력**입니다. 학습 데이터도 배포도 같습니다(train = deploy).

```text
env ─▶ (NoisyEnv) ─▶ obs_seen ─▶ StateEstimator.update ─▶ seen ─▶ build_obs ─▶ ONNX ─▶ [steer, long] ─▶ Command
                                      ▲                                                                    │
                                      └──────────────── commit(실행된 명령) ◀───────────────────────────────┘
```

- 어떤 추정기 설정으로 학습했는지는 모델 메타데이터 `obs_source` = `estimator:<spec>`에 남깁니다(`estimator:st`, `estimator:st+filt`, 추정기 없이 학습했다면 `estimator:none`). spec은 `estimator.estimator_config`가 읽는 문자열 그대로입니다.
- 추정기는 환경의 **공칭** 모델 JSON을 씁니다(섭동은 모름). 벤치의 `est=`와 같습니다.
- 한 프레임의 호출 순서는 고정입니다.

```python
seen = est.update(obs_seen)                    # 프레임마다 한 번
x = build_obs(seen, path, corridor, hist)      # 프레임마다 한 번 (hist의 투영 hint, 미분 필터를 갱신)
cmd = action_to_command(policy(x), seen.gear, vehicle, seen.rpm)
hist.push(executed)                            # 실제로 보낸 명령 (섀도에서는 다른 주행기의 명령)
est.commit(executed)
```

- `build_obs`는 `Obs`에서 `t, x, y, yaw, vx, vy, yaw_rate`와 (v3) `steer_meas`만 읽습니다. 바퀴 신호, 기어, rpm, stamp는 읽지 않습니다. 그래서 DynEnv의 `Obs`와 게임(relay)의 `Obs`가 같은 상태라면 같은 벡터가 나옵니다(시계 원점이 달라도 같음, `tests/python/test_policy.py`).
- 차의 기준점은 `Obs`의 자세, 즉 base_link(뒤 차축 지면점)입니다.

## 3. 관측 (`float32` 76칸, v1/v2는 앞 74칸; 물리 단위 그대로)

유한하지 않은 값(NaN, Inf)은 0으로 봅니다. 각 값은 아래 범위로 자릅니다.

| 칸 | 이름 | 내용 | 자름 |
|---|---|---|---|
| 0 | `vx` | 차체 x 속도 (m/s) | −10 … 60 |
| 1 | `vy` | 차체 y 속도 (m/s, `Obs.vy`와 같은 측정점) | ±20 |
| 2 | `r` | yaw rate (rad/s) | ±5 |
| 3 | `ax` | 차체 x 가속도 (m/s²) = 저역 통과한 dvx/dt − r·vy | ±40 |
| 4 | `ay` | 차체 y 가속도 (m/s²) = 저역 통과한 dvy/dt + r·vx | ±40 |
| 5–10 | `steer_1, long_1, steer_2, long_2, steer_3, long_3` | 실행된 마지막 행동 3개, 최신이 먼저. 에피소드 시작에서는 0 | ±1 |
| 11–70 | 미리보기 | 12개 거리 × 5칸 (아래) | |
| 71–73 | `event_circuit, event_skidpad, event_accel` | 종목 one-hot. `launch`는 `accel`로 봄 | 0/1 |
| 74 | `steer_meas` | v3: 측정한 조향(정규화 명령 단위, + 왼쪽). 아래 | ±1 |
| 75 | `steer_meas_rate` | v3: `steer_meas`의 프레임 차분 (/s). 아래 | ±20 |
| 76–79 | `sr_fl, sr_fr, sr_rl, sr_rr` | v4: 바퀴 슬립비(`Obs.slip_ratio`, 휠속도 대 추정 속도). 아래 | ±1 |
| 80–91 | `vy@-k, r@-k, ax@-k, ay@-k` | v4: k = 6, 12, 24프레임(0.1, 0.2, 0.4 s) 전의 0–4칸 값(vy, r, ax, ay; 자름도 같음). 아래 | |

**가속도 필터.** 시간 간격은 측정 시각 차를 프레임 수로 반올림한 값(`round((t − t_prev)/DT)·DT`)입니다. 1/60 s 고정이라 게임 시계의 흔들림이 들어오지 않습니다. 속도 차분을 시정수 0.05 s(`ACC_TAU_S`)의 1차 저역 통과로 거릅니다. 첫 프레임과 12프레임(0.2 s)이 넘는 공백 뒤에는 0에서 다시 시작합니다. 같은 시각의 프레임이 다시 오면 필터 상태를 유지합니다.

**측정 조향 (v3).** `Obs.steer_meas`(정규화 조향, + 왼쪽, `None`이면 측정 없음)입니다. 정책이 낸 명령이 아니라 액추에이터를 지나 실제로 걸린 조향입니다.

- DynEnv: 그 프레임에 플랜트가 쓴 조향(액추에이터 블록과 전달 지연 뒤, 바퀴 컴플라이언스 앞 = 랙/컬럼 위치).
- 게임: `/ac/vehicle/state`의 `steering_deg_applied`(AC `car.steer`, + 오른쪽)를 `/ac/sensors/config`의 `vehicle.steer_lock_deg`로 나누고 부호를 바꾼 값(`ros_env.AcRosEnv.obs`). 가상 액추에이터(`actuator.ActuatedDriver`)를 쓰면 그 출력이 게임에 걸리므로 측정값에 그대로 보입니다.
- 실차: 같은 토픽의 조향 엔코더(16절 센서 목록).
- 측정이 없으면(`None`, 유한하지 않음) 행동 기록의 `steer_1`(마지막 실행 조향)을 쓰고 `hist.meas_missing`을 셉니다. `PolicyDriver.summary()`에 남습니다. 이런 환경은 v3 모델의 평가에 쓰지 않습니다.
- 변화율: (지금 − 직전 측정)/h, h는 가속도 필터와 같은 프레임 수 간격입니다. 첫 프레임과 12프레임이 넘는 공백 뒤는 0입니다. 같은 시각의 프레임이 다시 오면 값을 유지합니다. 저역 통과는 하지 않습니다(엔코더는 깨끗하고, 지연을 더하지 않으려고).

**바퀴 슬립비 (v4).** `Obs.slip_ratio`의 앞 네 값(FL, FR, RL, RR)입니다. 추정기는 이 값을 바꾸지 않고 넘깁니다.

- DynEnv: 플랜트의 슬립비(게임이 보고하는 것처럼 완화한 값, `kappa_obs`). 게임: relay `WheelState.slip_ratio`. 실차: 휠속도와 추정 속도로 계산한 측정 슬립비(`slipmeas.py`, MPC의 TC·ABS가 쓰는 것과 같은 값).
- 없으면(`None`, 4개 미만) 0을 넣고 `hist.sr_missing`을 셉니다(`PolicyDriver.summary()`의 `slip_ratio_missing`). 이런 환경은 v4 모델 평가에 쓰지 않습니다.

**차체 이력 (v4).** 새 프레임마다(같은 시각의 프레임이 다시 오면 그 프레임 값을 덮어씀) 0–4칸의 vy, r, ax, ay를 기록하고 k프레임 전 값을 넣습니다. 에피소드 시작 뒤 k프레임이 안 되었으면 가장 오래된 값을 씁니다. 공분산은 넣지 않았습니다. 지금 추정기(`st`)는 공분산을 내지 않는 결정적 예측기입니다.

**경로 미리보기.** 차의 위치를 경로에 투영한 호 길이 s₀에서 앞으로 `PREVIEW_M` = 0, 1, 2, 3, 5, 7, 10, 14, 19, 25, 32, 40 m 떨어진 12개 점마다 5칸입니다(점 순서대로, 점 안에서는 아래 순서).

| 칸 | 내용 | 자름 |
|---|---|---|
| `e_y` | 그 경로점의 차 좌표계 y (m, + = 차의 왼쪽). 0 m 점에서는 차의 경로 이탈 거리의 부호를 바꾼 값 | ±25 |
| `e_psi` | 경로 방향 − 차의 yaw (rad, ±π로 감음) | |
| `kappa` | 경로 곡률 (1/m, + = 왼쪽) | ±0.5 |
| `w_left` | 경로에서 왼쪽 코리도 경계까지 (m, 안쪽이 +) | ±10 |
| `w_right` | 경로에서 오른쪽 코리도 경계까지 (m, 안쪽이 +) | ±10 |

- 닫힌 트랙은 한 바퀴를 넘으면 감습니다. 열린 경로(Skidpad, Acceleration의 `Route`)는 끝을 넘으면 마지막 방향으로 곧게 이어지고, 시작 앞은 시작점에 붙습니다.
- 코리도는 `course.corridor(path)` → `Corridor(s, left, right)`(경로에서 m, + = 왼쪽, 따라서 오른쪽 경계는 보통 음수)입니다. `w_right` = −right입니다. 경계는 콘 줄(콘 중심)이므로 차의 반폭과 콘 반지름은 정책이 스스로 빼야 합니다. 코스에 `corridor`가 없으면 경로의 `width_l`/`width_r`를 씁니다(열린 경로의 50 m 자리 값은 10 m로 잘림).
- Skidpad처럼 같은 자리를 여러 번 지나는 경로에서는 지난 프레임의 투영 위치(`hist.hint`)부터 찾습니다.

**정규화는 모델 안에서 합니다.** `build_obs`는 물리 단위를 냅니다. 학습 데이터의 칸별 평균·표준편차(표준편차 하한 1e-3, 종목 one-hot은 평균 0·표준편차 1로 고정, `Dataset.stats()`)를 내보낼 때 그래프 안에 `(obs − mean)/std`로 넣습니다. 같은 값을 메타데이터에도 적습니다(확인용). 그래서 쓰는 쪽은 정규화를 신경 쓰지 않고 원시 관측을 넣습니다.

## 4. 행동

| 칸 | 이름 | 뜻 |
|---|---|---|
| 0 | `steer` | 조향 명령, + 왼쪽. `Command.steer`와 같음 |
| 1 | `long` | ≥ 0이면 스로틀 = long, 브레이크 0. < 0이면 스로틀 0, 브레이크 = −long |

- 둘 다 [−1, 1]로 자릅니다. 유한하지 않은 출력이 나오면 `[0, −1]`(직진 제동)입니다.
- 명령 → 행동(라벨, 기록): `long` = throttle − brake를 자른 값.
- 기어: 기어가 0 이하이고 스로틀 > 0.05면 1단. 자동 변속 차량은 rpm으로 올리고 내립니다(`PathDriver`와 같은 규칙).
- **v2 조향 변화율 제한.** 주행기는 네트워크의 절대 조향을 직전 프레임에 **실행된** 조향(행동 기록 맨 앞)에서 `act_steer_rate` × `DT` 안으로 자릅니다(`contract.slew_steer`). 행동 기록과 추정기 commit에는 제한된(실행된) 명령이 들어갑니다. `long`은 제한하지 않습니다. 0이면 제한이 없습니다.
  - 값은 차량 프로필(`laplab-vehicle-profile/1`)에서 옵니다. `policy.driver.profile_steer_rate(profile)`은 액추에이터가 낼 수 있는 가장 빠른 조향 속도(속도 0–40 m/s, 횡가속 0에서 `actuator.steer_rate`의 최댓값, 유효숫자 3자리)입니다. 정책은 액추에이터가 못 내는 속도를 요구하지 않고, 하중에 따른 감소는 플랜트 몫입니다. 예시 프로필 `docs/profiles/fs_eps_example.json`에서 1.9 /s입니다. 학습(`dagger.py`/`train.py --steer-profile`)과 배포가 같은 함수를 씁니다.
  - 라벨은 교사의 절대 조향(제한 전)입니다. 같은 제한이 DAgger 수집의 학생 실행, 검증, 배포에 들어갑니다(train = deploy).

## 5. 모델 파일 (ONNX)

| 이름 | 방향 | 자료형·모양 | 내용 |
|---|---|---|---|
| `obs` | 입력 | float32 [N, 76] (v1/v2: 74) | 원시 관측 |
| `act` | 출력 | float32 [N, 2] | `[steer, long]` |

- opset 17. TorchScript 내보내기(`dynamo=False`, `verbose=False`; cp949 콘솔에서 dynamo 쪽 진행 출력이 실패함).
- 메타데이터(`metadata_props`, 모두 문자열):

| 키 | 값 |
|---|---|
| `contract` | `ac-drive-policy` |
| `contract_version` | `4` (v1/v2/v3 모델은 `1`/`2`/`3`) |
| `obs_size`, `act_size` | `92`(v3: `76`, v1/v2: `74`), `2` |
| `act_names` | `steer,long` |
| `dt` | `0.016666667` |
| `preview_m` | `0,1,2,3,5,7,10,14,19,25,32,40` |
| `events` | `circuit,skidpad,accel` |
| `obs_layout` | 칸 이름, 행동 이름, dt, 필터 시정수, 자름 범위의 SHA-1 앞 12자리(그 버전의 배치로 계산; v1/v2 값은 그대로). 버전을 올리지 않고 배치를 바꾼 실수를 잡습니다 |
| `obs_source` | `estimator:<spec>` |
| `obs_norm` | `in_graph` |
| `obs_mean`, `obs_std` | JSON 목록, `obs_size`개 |
| `act_steer_rate` | v2 이상 필수: 조향 변화율 제한 (정규화 조향/s, `0` = 제한 없음) |

- 그 밖의 키(학습 실행 이름, 교사, 데이터셋)는 자유롭게 더할 수 있습니다. 계약 키와 이름이 겹치면 안 됩니다.
- **거절 규칙.** `PolicyDriver`는 읽을 때 위 키를 모두 확인합니다. 키가 없거나 하나라도 다르면(`dt`는 1e-6, 미리보기 거리는 1e-9 안) `ContractError`로 거절하고 이유를 모두 적습니다. 입력·출력 이름과 모양도 확인합니다.
- `obs_source`는 거절 사유가 아닙니다(추정기 비교는 실험일 수 있음). 대신 벤치에서 `LAPLAB_POLICY_EST`를 주면 같아야 합니다(7절).
- 버전과 제한값도 같은 방식입니다. `PolicyDriver(..., expect_version=, expect_steer_rate=, profile=)`(벤치: `LAPLAB_POLICY_CONTRACT`, `LAPLAB_POLICY_STEER_RATE`, `LAPLAB_POLICY_PROFILE`)를 주면, 버전이 다르거나 모델의 `act_steer_rate`가 차의 제한과 다를 때 거절합니다. 제한이 있는 차에서는 v1 모델(제한 0)도 거절합니다.
- 모델 파일은 `bridge/recordings/models/policy/`(git 제외)에 둡니다. 저장소에 넣지 않습니다.

## 6. 데이터셋

```text
bridge/recordings/datasets/<name>/
    dataset.json
    shard_<prefix>_<k>.npz
```

| shard 배열 | 자료형·모양 | 내용 |
|---|---|---|
| `obs` | float32 [F, 76] (v1/v2: 74) | 추정기 출력으로 만든 관측 |
| `act_teacher` | float32 [F, 2] | 교사가 낼 행동 (라벨) |
| `act_exec` | float32 [F, 2] | 실제로 실행된 행동. BC에서는 교사와 같고, DAgger에서는 학생이나 섞은 명령 |
| `ep` | int32 [F] | 에피소드 번호 (데이터셋 안에서 고유) |
| `cond` | int16 [F] | 이 shard의 `cond_names` 번호 (읽을 때 `dataset.json`의 `conds` 번호로 바꿈) |
| `done` | uint8 [F] | 에피소드의 마지막 프레임이면 1 |
| `t` | float32 [F] | 에피소드 시작부터의 시간 (s) |
| `cond_names` | str [C] | 조건 이름 (벤치 `CONDITIONS`의 이름) |
| `meta` | str | 쓴 쪽의 머리말 JSON (계약, 버전, 배치, `obs_source`, 교사, prefix) |

- `dataset.json`: `format` = `laplab-dataset/1`, `contract`, `contract_version`, `obs_size`, `act_size`, `obs_layout`, `obs_source`, `teacher`(교사 spec, 예: `trim:<params.json>` 또는 `mpc.driver:make`), `conds`, `frames`, `episodes`, `shards`(파일, 프레임, 에피소드 수), `created`.
- 에피소드는 shard 하나 안에 있습니다(에피소드가 끝날 때만 shard를 씁니다). 작업 프로세스마다 다른 prefix로 자기 shard를 쓰고, 모두 끝나면 부모가 `index_dataset()`으로 `dataset.json`을 만듭니다. shard끼리 계약·버전·배치·`obs_source`가 다르면 색인을 거절합니다.
- `load_dataset()`은 `format`, 계약, 크기, 배치(그 버전의 것)가 다르거나 버전이 `SUPPORTED_VERSIONS` 밖이면 거절합니다. v1과 v2 데이터셋은 관측과 라벨이 같아 함께 씁니다. v3 데이터셋은 76칸이라 v1/v2와 섞으면 거절합니다. 학습은 데이터셋의 버전으로 내보냅니다(v1/v2 데이터 → v2 모델, v3 데이터 → v3 모델). 새 기록은 언제나 `CONTRACT_VERSION`(3)입니다.
- **기록기.** `DatasetRecorder`는 `run_episode(..., recorder=)`의 `on_frame(t, obs_true, obs_seen, cmd, shadows, driver_log)`를 구현합니다. **자기 추정기**(데이터셋의 `obs_source`와 같은 spec, 공칭 모델)를 `obs_seen`으로 돌리고 실행된 명령을 commit하므로, 주행기가 안에서 무엇을 하든 관측은 배포 때의 추정기 출력과 같습니다(테스트로 확인). `teacher="exec"`이면 실행된 명령이 라벨이고, 섀도 이름을 주면 그 섀도 주행기의 명령이 라벨입니다(DAgger). `driver_log["stop_mode"]`가 참인 프레임은 기본으로 기록하지 않습니다.

## 7. 벤치와 Python에서 쓰기

```powershell
$env:LAPLAB_POLICY_ONNX = "bridge/recordings/models/policy/<name>.onnx"
$env:LAPLAB_POLICY_EST = "st"            # 선택: 모델의 obs_source와 다르면 거절
$env:LAPLAB_POLICY_CONTRACT = "3"        # 선택: 모델 버전이 다르면 거절
$env:LAPLAB_POLICY_PROFILE = "docs/profiles/fs_eps_example.json"   # 선택: 차의 조향 제한과 다르면 거절
pixi run python apps/laplab/bench.py --suite smoke --cand "name=pol,driver=policy.driver:make,est=st,events=skidpad" ...
```

- 벤치 후보의 `params`는 숫자만 받으므로 모델 경로는 후보의 `model=` 칸(`--cand "...,driver=policy.driver:make,est=st,model=<x.onnx>"`, 벤치가 factory에 `model=`로 넘김)이나 환경 변수로 줍니다(작업 프로세스가 물려받음). 모방 학습 쪽은 `model=`을 씁니다([11_imitation.md](11_imitation.md)).
- 정책이 섀도로 `act()`를 불렀는데 다른 명령이 실행됐으면 `PolicyDriver.replace_executed(cmd)`로 행동 기록 맨 앞을 실행된 명령으로 바꿉니다(DAgger의 beta 혼합).
- 후보의 `est=`는 모델의 `obs_source` spec과 같아야 합니다. 벤치의 `EstimatedDriver`가 추정기를 돌리고 `PolicyDriver`는 그 출력을 받습니다.
- Python: `PolicyDriver(model, path, vehicle, course=course, estimator=StateEstimator(...))`처럼 추정기를 직접 넘기면 `PolicyDriver`가 update/commit합니다. `factory(model, **kw)`는 벤치 형식의 factory를 돌려줍니다.
- 종목은 `course.kind`에서, 코리도는 `course.corridor(path)`에서 가져옵니다(없으면 경로 폭).
- onnxruntime CPU, 스레드 1개가 기본입니다. `gpu=True`이면 CUDA를 먼저 씁니다(작은 MLP에서는 이득이 없음).

## 8. 섀도 기록과 게이트

**섀도.** 기존 주행기(trim 또는 MPC)가 차를 몰고 정책은 매 프레임 제안만 합니다.

- 추정기는 하나를 같이 씁니다. **실행된 명령**을 commit합니다(지금의 `EstimatedDriver.act`는 자기 주행기의 명령을 commit하므로 섀도 래퍼가 따로 필요합니다).
- 정책은 `PolicyDriver.propose(seen)` → (명령, 행동, 관측)으로 제안하고, `executed(cmd)`로 실행된 명령을 행동 기록에 넣습니다. 관측의 행동 기록은 실행된 명령이므로 학습 때(BC: 교사가 실행)와 같습니다.
- 기록은 프레임 로그(`bridge/recordings/frames/`, 계획 3.3)에 정책을 섀도 주행기 `policy`로 넣고, 따로 한 줄 JSON(`policy_shadow.jsonl`)을 씁니다.

```json
{"t": 12.35, "frame": 741, "obs": [74개], "act": [0.21, 0.63], "cmd": {"steer": 0.21, "throttle": 0.63, "brake": 0.0},
 "exec": {"source": "trim", "steer": 0.19, "throttle": 0.70, "brake": 0.0},
 "gate": {"ok": true, "reason": "", "margin_min_m": 0.42, "alpha_f_max_deg": 6.8, "alpha_r_max_deg": 3.1,
          "steer_dev": 0.02, "long_dev": 0.07, "cone_clear_m": 0.31},
 "agree": {"frames": 741, "steer_within_band": 733, "gate_ok": 739}}
```

- 일치 수: 조향 차이가 대역(0.15) 안인 프레임 수, 게이트를 통과한 프레임 수. 끝에 `summary.json`에 조향 RMSE(정책 − 실행)와 함께 적습니다. G2의 기준은 게임의 섀도 조향 RMSE가 DynEnv의 1.5배 이하입니다.

**게이트(정책이 실제로 몰 때).** 매 프레임 정책의 명령을 쓰기 전에 확인합니다.

1. 정책 명령을 0.5 s(30프레임) 유지한다고 보고 `est.rollout_from_now([cmd] * 30)`로 예측합니다(정책을 30번 다시 돌리는 폐루프 예측은 비싸서 쓰지 않음).
2. 예측한 모든 상태가 코리도 안: 차 가장자리에서 코리도 경계까지 ≥ 요구 여유. 요구 여유는 코스 기준입니다(2026-12-04): clip(그 점에서 경로 자체의 여유 − 0.20 m, 0, 0.10 m). 경로 자체의 여유 = min(왼쪽 폭, 오른쪽 폭) − 차 반폭입니다. Skidpad의 경주선은 여유가 0.23 m뿐이라 고정 0.10 m이면 정책이 경로에서 0.13 m만 벗어나도 트립이 났습니다(G2 코리도 트립의 예측 여유 0.07–0.099 m). 넓은 코스에서는 그대로 0.10 m입니다.
2b. 예측한 차체가 알려진 콘에 닿지 않음(2026-12-04): 차체 상자(뒤 차축 기준 앞 `front_m`, 뒤 `rear_m`, 반폭)에서 콘까지 여유 ≥ `cone_margin_m`(0 m)입니다.
   - 여유는 timing의 콘 접촉 판정(상자를 콘 반경 0.12 m만큼 넓힘)을 거리로 바꾼 값입니다: max(bx − front, −rear − bx, |by| − 반폭) − 0.12.
   - 콘은 `make()`가 코스에서 가져옵니다(`course_cones`: Skidpad `geo`, Accel, 회로의 중심선 트랙). 지각 지도(`/ac/perception/map`)는 `GatedDriver.set_cones(xy)`로 넣습니다. 콘이 없거나 `cone_margin_m` < 0이면 이 확인은 꺼집니다.
   - 이유: 코리도는 경로 기준 좌우 폭 하나여서 Skidpad 교차부의 콘을 보지 못했습니다(docs/11 11.5–11.7).
3. 슬립 한계 아래: 앞 슬립각 ≤ `alpha_pk` + 1°(v1 모델 8.7°), 뒤 슬립각 ≤ `rear_cap`. 모델이 둘이면 작은 한계(min(v0, v1)).
4. 참조 명령(MPC, 없으면 trim; 섀도로 계속 돌림)과 가까움: |조향 차이| ≤ 0.15, |long 차이| ≤ 0.5.
5. 하나라도 어기면 그 프레임은 참조 명령을 씁니다(fallback). 한 번 넘어가면 최소 15프레임(0.25 s) 참조로 가고, 6프레임 연속 통과한 뒤 12프레임에 걸쳐 섞어서 돌려줍니다(명령 = (1 − w)·참조 + w·정책, w가 선형으로 오름; 섞는 동안 확인에 실패하면 다시 참조). 넘어간 횟수와 정책 비율(w의 합)을 기록합니다(G2 기준: 게이트 트립 < 5 %).
6. 설정은 `GateConfig`이고 `LAPLAB_GATE_CFG`(JSON, 예: `{"margin_dev_m": 0, "blend": 0}` = G2 때의 게이트)로 바꿉니다. 참조 MPC는 가상 액추에이터(`act_profile`)를 `set_actuator`로 전달받습니다.

## 9. 측정값 (2026-12-03, 이 PC, 게임 실행 중, 낮은 우선순위 프로세스)

| 항목 | p50 | p99 |
|---|---:|---:|
| ORT CPU 추론, MLP 64×64 | 0.028 ms | 0.079 ms |
| ORT CPU 추론, MLP 256×256 | 0.035 ms | 0.103 ms |
| ORT CPU 추론, MLP 256×256×256 | 0.050 ms | 0.165 ms |
| `build_obs` (oval, Python) | 0.21 ms | 0.48 ms |
| `PolicyDriver.act` 전체 (추정기 `st` + `build_obs` + 3×256 추론) | 0.60 ms | 1.30 ms |

- 목표(ORT CPU p99 < 0.3 ms)를 만족합니다. 프레임당 비용의 대부분은 Python 쪽 관측 만들기와 추정기입니다.
- torch ↔ ONNX 일치: 최대 차이 3–5e-7(기준 1e-5).

## 10. 확인된 것과 정하지 않은 것

- **확인(`tests/python/test_policy.py`):** DynEnv의 `Obs`와 같은 상태의 게임 형식 `Obs`(다른 시계 원점, 바퀴 신호 없음, 다른 기어·rpm)에서 추정기 없이도 `st`를 거쳐도 같은 벡터. 경로 기하(이탈 부호, 코리도 폭, 곡률 방향). 가속도 필터. 행동 ↔ 명령. 메타데이터 불일치 거절(버전, 크기, 미리보기, dt, 배치, 계약 이름, 키 없음). ONNX 일치 ≤ 1e-5. 무작위 MLP를 내보내 `PolicyDriver`로 DynEnv에서 120프레임. 벤치 factory(`policy.driver:make`). 데이터셋 쓰기·색인·읽기, 기록 관측 = 배포 관측, 다른 버전 거절. `run_episode(..., recorder=)` 훅과 `course.corridor(path)`로 oval 한 바퀴 기록(정지 구간 제외; 훅이 없는 버전에서는 건너뜀).
- 정하지 않은 것:
  - 정책 출력의 속도 목표나 시간 계획은 없습니다. 속도는 정책이 직접 정합니다.
  - 슬립각은 관측에 없습니다(게임의 `privileged: false` 조건과 맞추려고). 바퀴 슬립비는 v4부터 있습니다(13절).
  - Skidpad의 바퀴 수·구간(어느 원의 몇 번째 바퀴)은 관측에 없고 경로 미리보기로만 압니다.
  - 섀도와 게이트 코드(2026-12-03 밤): 섀도는 `drive.py --shadow`가 그대로 맡습니다. `PolicyDriver.commit_executed`가 행동 기록 맨 앞을 실행된 명령으로 바꿉니다(`external_commit`). 게이트는 `policy/gate.py`의 `GatedDriver`이고, 후보로는 `driver=policy.gate:make,est=st,model=<onnx>,params=<참조 params>`처럼 씁니다. 참조는 trim이고, `LAPLAB_GATE_REF=mpc`이면 MPC입니다. 예측 모델은 `LAPLAB_GATE_MODEL`(기본 v3c)이고, 결과 `driver.gate`에 정책 비율·트립·사유가 남습니다. 8절과 다른 점은 두 가지입니다. 슬립 한계는 앞·뒤 모두 그 모델의 `alpha_pk` + 1°이고, 예측 상태는 3프레임마다 확인합니다.

## 11. v2 근거 (2026-12-03 제안, 같은 날 채택)

근거는 [11_imitation.md](11_imitation.md) 8절입니다. 실험용 모델은 `ac-drive-policy-x`(`policy/features.py`)로 돌렸고 v1 모델과 `PolicyDriver`는 바뀌지 않았습니다.

**관측: 바꾸지 않습니다.** 추정 슬립각(앞·뒤, 차체), 필터한 슬립각, yaw rate 오차, 더 긴 행동 기록(10개)을 시험했습니다. 라벨 RMSE는 최대 long 12 %, 조향 3 % 줄었고 폐루프는 모두 v1보다 나빴습니다. 라벨 잡음의 대부분은 trim 교사의 숨은 상태(페달 기억, 경로 오차 적분, 슬립 필터)라 추정기에서 되살릴 수 없습니다. 입력이 아니라 교사(NMPC)를 바꿉니다. 슬립각은 v1 관측의 결정적 함수이기도 합니다.

**행동: 절대값 + 정책 쪽 조향 변화율 제한 (선택).**
- 행동은 v1처럼 `[steer, long]` 절대값입니다. 주행기(`PolicyDriver`)가 조향을 직전 **실행된** 조향에서 `act_steer_rate` × dt 이내로만 움직입니다. 행동 기록 칸에는 제한된(실행된) 명령이 들어갑니다(v1의 "행동 기록 = 실행된 명령" 규칙 그대로).
- 학습 = 배포: 같은 제한 코드가 DAgger 수집의 학생 실행, 검증, 배포에 들어갑니다(`XPolicyDriver.shape_action`이 원형). 라벨은 교사의 절대 조향(제한 전)입니다.
- 값은 차량 프로필에서 옵니다(`laplab-vehicle-profile/1`, [14_actuators.md](14_actuators.md); `actuator.steer_rate(profile)`의 명목값 또는 그보다 조금 작은 값). ONNX 메타데이터에 `act_steer_rate`(정규화 조향/s)와 프로필 이름을 적고, 배포하는 차의 프로필과 다르면 주행기가 거절합니다(train = deploy, `obs_source`와 같은 방식).
- long은 제한하지 않습니다(페달 액추에이터의 지연·변화율은 프로필의 플랜트 쪽 모델이 맡음).
- 버린 것: 변화율 행동(출력 = 조향 변화율, 주행기가 적분). DAgger 한 번 뒤 학습 안 한 코스에서 4 DNF, 라벨이 대부분 ±1로 잘림, 오차 누적.

**데이터 쪽 규칙 (계약 밖, 함께 바꿀 것).** 액추에이터 동역학은 플랜트(DynEnv 모델의 `actuator` 블록)에서 프로필 `dr` 범위로 에피소드마다 무작위화합니다(`collect.py --act-profile`). 교사는 그 액추에이터를 알아야 합니다(NMPC + `actuator.mpc_limits`); 예시 프로필에서 trim set C는 24회 중 19회 DNF였습니다.

**버전.** coordinator가 채택했습니다(2026-12-03). `CONTRACT_VERSION` = 2: 메타데이터 `act_steer_rate`가 필수이고 관측 배치는 v1과 같습니다. v1 모델은 제한 없이 계속 돕니다. 배포 쪽이 버전이나 제한값을 밝히면 다른 모델은 거절하고, 제한이 있는 차에서는 v1 모델도 거절합니다(4절, 5절).

## 12. v3 근거 (2026-12-04, coordinator 결정)

- 실패: v2 학생(MPC 교사, DAgger 5회)은 EPS 액추에이터가 있는 검증에서 held-out Skidpad 8회 중 3–6회, endurance 8회 모두 DNF였습니다([11_imitation.md](11_imitation.md) 10.1). 정책은 자기 명령(행동 기록)만 보고 실제 조향이 얼마나 늦게 따라오는지는 모릅니다. 같은 관측에서 액추에이터 상태가 다르면 맞는 행동이 다르므로, 데이터를 늘려도 풀리지 않는 문제입니다.
- 해결: 측정 조향(실제로 걸린 조향)과 그 변화율을 입력으로 둡니다. 실차에는 조향 엔코더가 있으므로(16절 `steering_deg_applied`) 옮겨 갈 수 있는 입력입니다. 교사 MPC가 `mpc_limits`로 액추에이터 상태를 아는 것과 같은 정보를 정책에 줍니다.
- 칸을 끝에 붙여 v1/v2의 칸 번호와 배치 해시를 그대로 둡니다. v1/v2 모델은 앞 74칸으로 계속 돕니다.
- 결과와 G2b는 [11_imitation.md](11_imitation.md) 11절입니다.

## 13. v4 근거 (2026-12-05, 특권 증류 1단계)

- 목적: 특권 교사(참 그립을 아는 MPC)를 흉내 내는 학생은 교사가 아는 그립·미끄러짐을 센서 이력에서 짐작해야 합니다. v3 관측에는 바퀴 신호가 없고(10절 "바퀴 신호는 관측에 없음"), 이력은 행동 3개뿐이었습니다.
- 더한 것은 모두 실차 센서입니다: 휠속도에서 나온 슬립비(실차 `slipmeas.py`, MPC의 TC·ABS 입력), 그리고 추정기 출력의 짧은 이력(IMU 가속도와 yaw rate가 들어간 값). 페달 되먹임은 따로 칸을 두지 않았습니다. 행동 기록(5–10칸)이 실행된 명령이고, 실차에 페달 위치 센서가 생기면 v5에서 측정값으로 바꿉니다.
- 칸을 끝에 붙여 v1–v3의 칸 번호와 배치 해시를 그대로 둡니다. v3 해시(`cb512676bf6a`)는 바뀌지 않습니다.
- 게임 형식의 `Obs`도 슬립비를 가지므로(relay `WheelState`), DynEnv와 게임이 같은 상태에서 같은 벡터를 냅니다(`tests/python/test_policy.py`).
- 결과는 [10_nmpc.md](10_nmpc.md) 16절입니다.
