# 모방 학습: BC → DAgger (`apps/laplab/policy/`)

계획의 작업 B2입니다. 교사 주행기를 DynEnv에서 흉내 내는 작은 MLP 정책을 만들고, 계약 `ac-drive-policy` v1([09_policy_contract.md](09_policy_contract.md))로 ONNX로 내보내고, 벤치에서 교사와 폐루프로 비교합니다. 교사는 지금 trim 주행기(Skidpad set C)입니다. 계획대로 trim은 파이프라인을 세우는 용도이고, 진짜 교사는 NMPC(A1, [10_nmpc.md](10_nmpc.md))입니다. 교사는 벤치 후보 spec 하나라서 바꾸는 것은 설정 변경입니다(6절).

## 1. 구성

| 파일 | 하는 일 |
|---|---|
| `policy/collect.py` | 도메인 무작위화한 DynEnv 에피소드를 돌려 데이터셋을 씁니다. 교사가 몰거나(BC), 학생이나 beta 혼합이 몰고 교사가 섀도로 라벨을 붙입니다(DAgger). |
| `policy/train.py` | BC 학습(MLP, 정규화, 조향 가중 손실), ONNX 내보내기와 일치 검사 |
| `policy/evaluate.py` | 학생과 교사를 `bench.run_bench`로 같은 조건에서 돌리고 짝지은 차이(gap)를 냅니다. |
| `policy/dagger.py` | BC → DAgger 반복(수집 → 합치기 → 처음부터 다시 학습 → 평가) |
| `tests/python/test_imitation.py` | 합성 데이터 학습 루프, 에피소드 분할, 무작위화, 혼합 주행기, 교사 상태 동기화, DynEnv DAgger 에피소드 1개 |

```powershell
# BC 데이터 (교사가 몲)
pixi run python apps/laplab/policy/collect.py --name skid_bc0 --episodes 200
# 학습 + ONNX
pixi run python apps/laplab/policy/train.py --data skid_bc0 --name skid_bc0_mlp
# 폐루프 평가 (교사 결과는 캐시)
pixi run python apps/laplab/policy/evaluate.py --onnx bridge/recordings/models/policy/skid_bc0_mlp.onnx
# BC → DAgger 4회
pixi run python apps/laplab/policy/dagger.py --run skid_dg --bc-data skid_bc0 --iters 4 --episodes 100 --betas 0.5,0.25,0,0 --twin
```

- 데이터셋은 `bridge/recordings/datasets/<name>/`, 모델은 `bridge/recordings/models/policy/<name>.onnx`(+ `.train.json`), DAgger 기록은 `bridge/recordings/imitation/<run>/`(`dagger.json`, `table.md`)입니다. 모두 git에 넣지 않습니다.
- 자원: 게임 잠금(`bridge/recordings/.game.lock`)을 살아 있는 프로세스가 잡고 있으면 작업 프로세스는 2개까지, 학습은 CPU 2스레드입니다(`collect.budget`). 단계마다 다시 확인합니다. 작업 프로세스는 낮은 우선순위입니다.

## 2. 데이터 수집

**코스.** 기본은 KSAE 채점 Skidpad, ACL Proving Ground `all` 맵(`skidpad:acl_proving_ground-all:ksae`), 교사 후보 `name=C,driver=trim,params=<set C>,transitions=clothoid`입니다. `--event skidpad:FSK-2026-Skidpad:ksae`처럼 다른 코스를 넣거나 섞을 수 있습니다(에피소드마다 번갈아).

**도메인 무작위화 (에피소드마다, `collect.sample_specs`).**

| 항목 | 범위 |
|---|---|
| 모델 | v0, v1 번갈아 |
| 타이어 마찰 | 앞 ×U(0.92, 1.08), 뒤 = 앞 × U(0.96, 1.04) |
| 액추에이터 지연 | +1프레임 30 % |
| 출발 자세 | 옆 ±0.15 m, 앞뒤 ±0.10 m, yaw ±1.5° |
| 센서 조건 (벤치 `CONDITIONS`) | nominal 40 %, loc low/mid 15 %씩, loc high 10 %, latency 2f/3f 10 %씩 |
| 시드 | 10000 + 1000·seed + i (벤치 평가 시드는 0부터) |

- 벤치의 모델 섭동 12개(정확한 값)는 무작위 범위 안에 있지만 같은 값이 나오지는 않습니다.
- **관측은 언제나 추정기 출력입니다.** `DatasetRecorder`가 차가 감지한 것(`obs_seen`)에 자기 추정기(기본 `st`, 공칭 모델 = 그 에피소드의 v0/v1)를 돌리고 실행된 명령을 commit합니다. 추정기 spec은 `--est`로 바꿉니다(예: `st+act=1`, 07장의 게임 전송 지연 1프레임). spec은 데이터셋의 `obs_source`와 ONNX의 `obs_source`에, 추정기가 가정한 액추에이터 지연(모델별)은 `dataset.json`의 `est_delay_frames`와 ONNX 메타데이터 `est_delay_frames`에 남습니다.
- **교사는 참 상태를 봅니다(특권 교사, `--teacher-obs true`).** 센서 잡음 조건에서도 교사의 명령은 깨끗하고, 학생은 잡음 섞인 추정기 출력 → 깨끗한 교사 행동을 배웁니다. 벤치 평가의 교사는 특권이 없습니다(차가 감지한 것을 봄).
- 학생의 경로는 교사의 경로 파라미터(`line` 등)와 코스 옵션(`transitions`)으로 만듭니다(`collect.student_spec`). 학습과 배포의 경로 미리보기가 같아야 하므로 ONNX를 벤치에 넣을 때도 같은 spec을 씁니다.
- 한 에피소드가 shard 하나입니다. `episodes.jsonl`에 에피소드별 조건, 결과, 교사 비율, 라벨 차이를 적습니다.

## 3. 학습

- `PolicyMLP` 2 × 256, ELU, 출력 tanh. 입력은 `Dataset.stats()`의 평균·표준편차로 정규화(그래프 안).
- 손실: 행동 제곱 오차, 조향 가중 4, long 1. AdamW lr 1e-3 → 3e-5 코사인, 배치 1024, 40 epoch(DAgger 합친 데이터는 BC와 비슷한 경사 단계 수가 되도록 epoch를 줄임, 최소 10).
- 검증: 에피소드의 10 %를 통째로 뺌(프레임 단위로 섞지 않음).
- 내보내기: `export.export` + `parity`(무작위 관측과 데이터 관측 4096개, 최대 차이 ≤ 1e-5). 메타데이터에 실행 이름, 교사 spec, 데이터셋, 은닉층, 추정기 지연을 더 적습니다.

## 4. 평가

- `bench.run_bench`로 {교사, 학생} × KSAE Skidpad × {v0, v1} × 조건.
- `accept`: nominal + 모델 그룹 11개(grip, 앞/뒤 balance, 지연 +1, 출발 자세; `robust.CHECK_SET`), 결정적이라 시드 1개. B2 합격 기준의 집합입니다(모델 2개 × 12 = 24회).
- `noise`: loc mid, loc high(시드 0–2), latency 3f(결정적) = 모델당 7회.
- gap = 학생 비용 − 교사 비용을 같은 (모델, 조건, 시드)끼리 짝지어 평균. DNF는 벤치 비용(1000 + …) 그대로라 평균 gap은 DNF가 지배합니다. 둘 다 완주한 짝의 평균(`gap (both ok)`)을 따로 적습니다.

## 5. DAgger에서의 교사 상태

trim 교사는 상태를 가집니다: 페달 변화율 제한의 페달 기억(`thr`, `brk`), 경로 오차 적분, 슬립각 필터, 속도 PI 적분. 섀도로 라벨만 붙일 때 교사는 학생이 만든 궤적을 보지만 자기 기억을 가지고 있습니다.

- 궤적에서 오는 상태(오차 적분, 슬립 필터, 속도 PI)는 학생 궤적을 그대로 따라갑니다. 교사가 그 궤적을 몰았다면 가졌을 값과 같습니다.
- 페달 기억은 교사 자신의 명령에서 옵니다. 학생이 다른 페달을 밟았으면 교사의 기억은 실제 차의 페달 상태와 달라집니다.
- 두 가지 처리를 만들고 비교했습니다(7절).
  - `--sync exec`: 매 프레임 교사의 페달 기억을 실행된 명령으로 바꿉니다(`collect.sync_state`; 주행기에 `sync_executed(cmd)`가 있으면 그것을 부름). 라벨은 "지금 차의 상태(실행된 페달 포함)에서 교사가 할 행동"이고 관측의 행동 기록으로 그 상태를 볼 수 있습니다. 대신 trim의 long 라벨은 학생이 방금 밟은 페달에서 변화율 한 걸음(프레임당 0.05) 안이라, 학생 자신의 페달을 거의 그대로 따라 하는 라벨이 됩니다.
  - `--sync own` (**기본**): 교사 기억을 교사 자신의 명령이 만든 대로 둡니다. 라벨은 관측만으로 덜 설명되지만(학습 손실이 더 큼) 학생의 페달에 묶이지 않습니다.
  - 처음 생각은 exec가 맞다는 것이었지만 폐루프에서는 own이 분명히 나았습니다(exec는 회차마다 느려지고 콘이 늘었고, own은 회차마다 좋아짐). 그래서 기본을 own으로 바꿨습니다.
- `--twin`은 다른 방식의 교사를 하나 더 돌려 두 라벨의 차이(`label_rmse_twin`, 조향과 long의 RMSE)를 적습니다.
- 학생도 마찬가지로, 혼합에서 교사가 몬 프레임에는 학생의 행동 기록 맨 앞을 실행된 명령으로 바꿉니다(`PolicyDriver.replace_executed`). 이것을 하지 않으면 학생이 섀도일 때 행동 기록이 자기 제안이라 관측이 배포 때와 달라집니다(고치기 전, 교사가 몬 궤적에서 섀도 학생의 조향 RMSE 0.41 → 고친 뒤 0.011).
- beta 혼합은 프레임마다가 아니라 30프레임(0.5 s) 구간마다 누가 몰지 뽑습니다(프레임마다 바꾸면 조향이 떨림).

## 6. NMPC 교사로 바꿀 때

```powershell
pixi run python apps/laplab/policy/collect.py --name skid_mpc_bc0 --teacher "name=mpc,driver=mpc.driver:make,est=st,params=<mpc.json>"
pixi run python apps/laplab/policy/dagger.py --run skid_mpc_dg --bc-data skid_mpc_bc0 --teacher "name=mpc,driver=mpc.driver:make,est=st,params=<mpc.json>"
```

- 교사는 `bench.driver_stack`으로 만들므로 벤치와 같은 MPC 스택입니다. 교사의 추정기(`est=st`)는 실행된 명령으로 commit됩니다. 특권 교사이면 그 추정기에 참 상태가 들어갑니다.
- `MpcDriver`에 `sync_executed(cmd)`를 두면 DAgger에서 교사의 기억(웜 스타트의 첫 입력, 조향·Fx 상태)을 실행된 명령에 맞출 수 있습니다. 없으면 페달 기억 동기화는 건너뜁니다(MPC의 초기 상태는 추정기에서 오므로 대부분 자연히 맞음).
- 학생의 경로는 교사 후보의 `params`(경로 파라미터)와 `transitions`에서 옵니다. MPC 후보에도 같은 Skidpad 경로 파라미터를 주어야 학생이 같은 미리보기를 봅니다.
- 평가의 교사 결과 캐시는 교사 spec으로 나뉩니다.
- MPC는 trim보다 프레임당 비쌉니다(RTI 수 ms). 수집 시간은 그만큼 늘어납니다.
- **추정기 지연.** 지금 데이터는 기본 `st`(액추에이터 지연 = 모델 JSON의 2프레임, 유효값)입니다. 게임의 전송 지연은 1프레임이고(07장), 물리적 1프레임 지연을 가진 모델 v2가 나오면 `--models <v2.json> --est st+act=1`로 다시 모읍니다. 이것은 벤치 후보의 `est=st,est_delay=1`과 같은 추정기 설정이고, ONNX의 `obs_source`가 `estimator:st+act=1`이 되어 `est_delay=1` 후보로만 돌아갑니다(`estimator:st` 모델을 `est_delay=1`로 돌리면 벤치가 거절, train = deploy). `collect.student_spec`은 ONNX의 `obs_source` spec을 그대로 `est=`에 씁니다.

## 7. 결과 (2026-12-03, DynEnv, KSAE Skidpad `acl_proving_ground-all`)

교사: trim set C(`transitions=clothoid`). 같은 조건의 벤치에서 교사는 `accept` 24회 DNF 0, 콘 0, 평균 20.018 s, `noise` 14회 DNF 5(loc high 6회 중 5회), 평균 566.6 s입니다(교사는 잡음 섞인 관측을 그대로 받고 추정기가 없음).

**데이터** (`skid_dg_d*`는 `exec` 실행의 DAgger 데이터).

| 데이터셋 | 누가 몲 | 에피소드 | 프레임 | 수집 중 DNF | 시간 |
|---|---|---:|---:|---:|---|
| `skid_bc0` | 교사 | 200 | 269 420 | 0 | 393 s (작업 4개) |
| `skid_dg_d1` | it0 50 % + 교사 50 % | 100 | 132 346 | 11 | 225 s (4개) |
| `skid_dg_d2` | it1 75 % + 교사 25 % | 100 | 134 739 | 0 | 487 s (2개) |
| `skid_dg_d3` | it2 | 100 | 137 681 | 0 | 489 s (2개) |
| `skid_dg_d4` | it3 | 100 | 136 269 | 0 | 518 s (2개) |

- 에피소드는 약 22 s(1300–1400 프레임, 정지 구간 제외). 압축 shard로 BC 데이터 43 MB, DAgger 회차당 22 MB.
- 학습은 CPU 2스레드(게임 잠금 중)로 90–170 s, ONNX 일치 최대 차이 0.9–3.0e-6(기준 1e-5)입니다. 평가 1회 60–150 s.
- `own` 비교 실행(`skid_dg_own`)의 DAgger 데이터는 `skid_dg_own_d1`–`d4`(회차당 100 에피소드, 13.3–13.4만 프레임, d1 수집 중 DNF 8, 이후 0, 회차당 수집 420–480 s, 작업 2개)입니다.

**BC와 DAgger의 폐루프 gap.** beta 0.5, 0.25, 0, 0. 두 실행은 같은 BC 데이터와 같은 it0에서 시작하고 교사 기억 처리(5절)만 다릅니다. gap = 학생 − 교사(짝지은 평균, s). accept = nominal + 모델 그룹, 2모델 × 12 = 24회. noise = loc mid·high 시드 3개 + latency 3f, 2모델 = 14회.

| 회차 | 학습 프레임 | `exec`: accept DNF / 콘 / gap | `exec`: noise DNF / 평균 | `own`: accept DNF / 콘 / gap | `own`: noise DNF / 평균 |
|---|---:|---|---|---|---|
| 교사 | | 0 / 0 / 평균 20.018 | 5 / 566.6 | | |
| it0 (BC) | 243k | 15 / 419 / +842.3 | 10 / 902.5 | (같음) | (같음) |
| it1 | 362k | 0 / 134 / +0.705 | 0 / 21.20 | 0 / 166 / +1.335 | 0 / 21.65 |
| it2 | 485k | 0 / 30 / +0.823 | 0 / 21.10 | 0 / 16 / +0.093 | 0 / 20.83 |
| it3 | 605k | 0 / 100 / +0.887 | 0 / 20.96 | **0 / 5 / +0.030** | 0 / 20.89 |
| it4 | 727k | 0 / 260 / +1.548 | 0 / 21.69 | 0 / 74 / +0.396 | 0 / 21.09 |

- BC(it0)에서 둘 다 완주한 9회만 보면 gap +2.64 s입니다.
- 학습 손실(마지막 epoch): BC 0.00013. `exec` it1–it4 0.00037 → 0.00099, `own` 0.00082 → 0.0024. 검증 조향 RMSE는 BC 0.012, DAgger 0.024–0.035.
- 추가로 `exec`의 it4 데이터 전체를 3 × 256, 60 epoch로 다시 학습: 손실 0.00069로 줄었지만 accept 콘 305, gap +3.16 s, noise DNF 1로 더 나빴습니다.
- `own` it3를 학습에 쓰지 않은 **FSK 2026 Skidpad**(KSAE)에서 같은 accept 집합으로 돌렸습니다: 교사 평균 20.002 s, 학생 DNF 0, 콘 19, gap +0.252 s.

**합격 기준 (B2).**

| 기준 | 결과 |
|---|---|
| KSAE Skidpad, nominal + 모델 그룹 DNF 0 | `own` it1–it4와 `exec` it1–it4 모두 0/24. BC는 15/24 |
| 평균 ≤ 교사 + 0.2 s | `own` it3 +0.030 s, `own` it2 +0.093 s는 만족. `exec`는 가장 좋은 회차도 +0.705 s로 못 맞춤. `own` it4는 +0.396 s로 다시 나빠짐 |
| DAgger gap < BC gap | 모든 DAgger 회차가 만족(BC +842 s, DNF 15) |
| ONNX 일치 ≤ 1e-5 | 모든 모델 0.9–3.0e-6 |

- 주의: 가장 좋은 회차를 합격 집합 결과로 골랐습니다. 회차 사이의 흔들림(`own` it3 +0.03 → it4 +0.40)이 커서, 한 회차의 숫자는 낙관적입니다. 다른 코스(FSK)에서 it3가 +0.25 s였던 것이 더 정직한 추정에 가깝습니다. 모델 선택에는 합격 집합과 다른 검증 집합(다른 시드의 무작위 섭동, 다른 코스)을 쓰는 것이 맞고, 아직 하지 않았습니다.
- 지금 가장 좋은 모델: `bridge/recordings/models/policy/skid_dg_own_it3.onnx`(`obs_source` = `estimator:st`, 2 × 256).

**본 것.**

- **BC는 실패했습니다.** 교사 궤적 위에서는 정확하지만(섀도 조향 RMSE 0.011) 학생이 몰면 몇 초 만에 경로에서 0.4–0.6 m 벗어나고 진동이 커져 24회 중 15회 차선 이탈입니다. 교사는 정상 원선회에서 경로 ±0.03 m 안이라 데이터에 벗어난 상태가 거의 없습니다(공변량 이동).
- **DAgger 한 번으로 DNF가 0이 됐습니다**(accept 15 → 0, noise 10 → 0). noise 집합에서는 학생이 벤치의 교사보다 낫습니다(교사 loc high 6회 중 5회 DNF, 학생 0회). 학생은 추정기를 거친 관측으로 특권 교사의 깨끗한 행동을 배웠고, 벤치의 교사는 잡음을 그대로 받기 때문입니다.
- **남은 비용은 거의 콘입니다.** `line` 1(가장 안쪽 반경, 안쪽 콘까지 여유 0.10 m) 경로라 0.1 m 안쪽으로 밀리면 콘(0.125 s)입니다. `exec` it1의 nominal은 v0 20.206 s(콘 1), v1 19.974 s(콘 1)로 콘을 빼면 교사와 0.1 s 안입니다. `own` it2의 nominal은 v0 20.110 s, v1 19.863 s(교사 20.136, 19.861)로 콘이 없습니다.
- **학생은 더 좋은 그립을 쓰지 못합니다.** `own` it2에서 grip ×1.05, 앞 grip ×1.05, 뒤 grip ×1.05는 교사보다 0.25–0.53 s 느리고 콘 2–4개입니다. 교사는 슬립각을 보고 속도를 맞추지만 학생의 관측에는 슬립각이 없고 속도는 거의 고정된 프로파일입니다. grip ×0.95 쪽은 교사와 0.05 s 안입니다.
- **`exec` 처리는 회차마다 느려졌습니다.** it2 nominal v0 20.65 s(콘 0)처럼 콘은 줄어도 시간이 늘었습니다. trim의 long 라벨이 학생이 방금 밟은 페달에서 변화율 한 걸음 안이라, 라벨이 학생 자신의 페달을 따라 하고(관측의 행동 기록으로 거의 맞힐 수 있음, 그래서 학습 손실은 작음), 속도 오차를 고치는 신호가 약합니다. 학생이 느리게 몬 데이터가 쌓일수록 그 속도를 배웁니다.
- **`own` 처리는 학습 손실이 더 크지만 폐루프는 더 좋았습니다.** 교사의 long 라벨이 교사 자신의 페달 궤적이라 학생의 페달에 묶이지 않습니다. 같은 학생 궤적에서 두 라벨의 차이(`--twin`): 조향 0.000(trim의 조향은 페달 기억을 쓰지 않음), long RMSE 0.06–0.12(회차 평균, 한 에피소드에서 0.21). 처리 방식이 long 라벨을 크게 바꾸고, 폐루프 결과(+0.03 대 +0.89 s, it3)도 크게 바꿨습니다. 학습 손실로 라벨 처리 방식을 고르면 틀린 쪽을 고르게 됩니다.
- **DAgger 라벨은 BC 라벨보다 관측으로 덜 설명됩니다.** 같은 모델(3 × 256, `exec` 데이터)의 라벨 RMSE(조향, long): BC 데이터 nominal 0.012, 0.012 / DAgger 데이터 nominal 0.019, 0.029, loc high 0.07, 0.055. trim의 행동은 관측에 없는 상태에 달려 있습니다: 실제 슬립각과 그 필터(`alpha_cap`을 넘으면 속도 목표를 깎고 yaw 피드백을 끔), 경로 오차 적분, 속도 PI 적분, 참 상태(학생은 잡음 섞인 추정). 교사가 몬 궤적에서는 이 상태들이 위치의 함수라 숨어도 되지만, 학생의 다양한 궤적에서는 같은 관측에 다른 라벨이 붙습니다. 회차 사이의 흔들림과 `own` it4의 후퇴도 이것으로 봅니다(확인은 안 함).
- 그래서 계획대로 **trim은 파이프라인 확인용**입니다. 기억이 적은 교사(NMPC: 초기 상태를 추정기에서 받고 매 프레임 다시 풂)로 바꾸면 라벨이 관측에 더 잘 맞을 것으로 봅니다. 확인은 NMPC 교사로 같은 실험을 해야 합니다.

**잘 안 된 것, 바꾼 것.**

- 처음 수집에서 섀도 학생의 행동 기록이 자기 제안이었습니다(실행된 명령이 아님). 혼합 회차에서 관측이 배포 때와 달라지므로 `PolicyDriver.replace_executed`를 넣었습니다(5절). 위의 모든 DAgger 결과는 고친 뒤입니다.
- 데이터가 늘 때 epoch를 줄이는 규칙(BC와 비슷한 경사 단계 수, 최소 10 epoch)은 손실이 아니라 시간 때문입니다. 용량·epoch를 늘린 시험(위)은 폐루프가 더 나빴습니다.

**시간 (2026-12-03, 게임이 도는 동안 대부분 작업 2개·CPU).** BC 수집 200 에피소드 393 s(작업 4개). DAgger 한 회차 = 수집 420–520 s + 학습 90–170 s + 평가 60–150 s, 약 11–13분. `exec` 4회차 전체 51분, `own` 4회차 약 51분.

**다음.**

- NMPC 교사로 BC → DAgger(`--teacher "name=mpc,driver=mpc.driver:make,est=st,params=<mpc.json>"`). 교사가 프레임당 더 비싸므로 수집 시간이 늘어납니다.
- 모델 선택용 검증 집합(합격 집합과 다른 무작위 섭동·코스)과 회차·학습 시드 여러 개로 흔들림 재기.
- 그립 적응: 슬립각 추정(추정기의 `slip`)을 관측에 넣을지(계약 버전 올림) 검토.
- v2 모델이 나오면 `--est st+act=1`로 다시 수집(6절).
