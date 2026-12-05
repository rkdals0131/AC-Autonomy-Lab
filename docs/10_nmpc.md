# Frenet 추종 NMPC (`apps/laplab/mpc/`, 작업 A1)

DynEnv와 게임에서 쓸 수 있는 비선형 MPC 주행기입니다. acados(v0.6.1, `docs/04`의 기본 환경)로 C 코드를 생성해 풉니다. bench·robust 후보로 바로 넣을 수 있습니다.

```text
driver=mpc.driver:make,est=st,params=<trim/path 드라이버의 best.json>,transitions=clothoid
pixi run python apps/laplab/robust.py --cand "name=mpc,driver=mpc.driver:make,est=st,params=<json>" --dyn-model <model.json> --track acl_proving_ground-all --event circuit
pixi run python apps/laplab/mpc/evaluate.py scen --dyn-model <model.json> --track FSK-2026-Skidpad --scoring ksae --transitions clothoid --params <json> --driver mpc --scenarios check
```

| 파일 | 하는 일 |
|---|---|
| `mpc/model_st.py` | 단궤도(single-track) 모델과 그 적합 `fit_st(dyn_params)`. 페달 역맵 `Pedals`, 정상상태 횡가속 한계 `steady_ay_max` |
| `mpc/ocp.py` | OCP 정식화, 빌드 캐시, 솔버 핸들 `build_solver(cfg)` / `MpcSolver` |
| `mpc/refs.py` | 경로를 따라 곡률·코리도·목표 속도를 노드별 파라미터로 만듦 (`PathRef`) |
| `mpc/driver.py` | `MpcDriver`, 팩토리 `make(path, vehicle, params, course=None)` |
| `mpc/evaluate.py` | 오프라인 점검: 적합 품질, robust 시나리오(슬립 피크·풀이 시간·폴백 포함) |

## 1. 모델: DynEnv 복궤도 모델을 단궤도로 증류

MPC 안의 모델은 축(axle) 단위 Magic Formula 타이어를 가진 단궤도 모델입니다. 상태 8개, 입력 2개입니다(A4부터 OCP는 실제 바퀴 각 상태를 더해 9개, 11.1).

- 상태 `x = [s, n, mu, vx, vy, r, delta, Fx]`: 경로 진행거리, 횡오프셋, 경로 대비 헤딩, 차체 속도, 요레이트, 앞바퀴 조향각, 종방향 합력.
- 입력 `u = [delta_dot, Fx_dot]`: 조향 속도와 힘 변화율. 조향·페달 명령은 상태에 들어 있어 부드럽게 바뀝니다.
- 축 하중: 정적 하중 + 종가속에 따른 하중 이동 + 공력(`v²`). 횡력 최대값은 하중 민감도 `(Fz/Fz_ref)^(ls-1)`와 횡가속에 따른 좌우 하중 이동 손실을 넣었습니다.
- 구동·제동 배분은 `tanh(Fx/150 N)`로 부드럽게 바꿉니다. 종·횡 결합은 마찰 타원 비율로 줄입니다.

적합(`fit_st`)은 DynEnv 복궤도 모델로 합성 기동 66개를 돌린 기록으로 합니다. 기동은 램프 조향(좌우), 스텝, 사인, 선회 중 제동·가속, 직선 가속·제동이고, 속도 유지는 PI가 맡습니다. 기록된 차체 힘과 요모멘트를 축 등가 횡력으로 나눈 뒤 축마다 최소자승(soft-L1)으로 맞춥니다. 적합 결과는 `bridge/recordings/models/mpc/`(gitignore)에 캐시되고, 저장소에는 계수가 들어가지 않습니다.

적합 품질 (계수가 아닌 오차 지표, 6–21 m/s 합성 기동 66개; A3에서 다시 잼):

| 지표 | v2 (기본) | v2 + 속도 그립 (`mpc_speed_grip` 1) | v1 |
|---|---|---|---|
| 앞축 횡력 R² (적합 전 → 후) | 0.9916 → 0.9979 | 0.9848 → 0.9983 | 0.987 → 0.9989 |
| 뒤축 횡력 R² | 0.9956 → 0.9993 | 0.999 → 0.9994 | 0.9993 → 0.9998 |
| 정상상태 최대 횡가속 오차, 9–21 m/s (ST − DT)/DT | −4.7 % … −3.6 % | −3.4 % … −2.2 % | −3.5 % … −2.3 % |
| 정상상태 횡가속 오차 평균 / p90 | 0.21 / 0.61 m/s² | 0.16 / 0.43 m/s² | 0.16 / 0.42 m/s² |
| 1 s 개루프 예측: 요레이트 오차 중앙값 / p90 | 0.75 / 2.73 °/s | 0.61 / 2.29 °/s | 0.79 / 2.39 °/s |
| 1 s 개루프 예측: 요 각 오차 중앙값 / p90 | 0.42 / 2.45° | 0.37 / 1.64° | 0.42 / 1.70° |
| 1 s 개루프 예측: 위치 오차 중앙값 / p90 | 0.04 / 0.33 m | 0.03 / 0.22 m | 0.04 / 0.24 m |

단궤도 모델은 9 m/s 이상에서 한계 횡가속을 2–5 % 낮게 봅니다(보수적). 6 m/s에서는 4 % 정도 높게 봅니다. 속도 그립 항(A3, 10절)은 v2의 속도별 횡 그립을 그대로 가져와 v2 오차를 v1 수준으로 줄이지만, DynEnv 폐루프에서는 endurance가 나빠져 기본은 끔입니다(10절).

## 2. OCP

- 비용(비선형 최소자승, Gauss–Newton): 횡오프셋 `n`, 코스 각 오차 `mu + atan(vy/vx)`, 속도 오차 `vx − v_ref`, 요레이트 오차 `r − vx·kappa`, 입력 변화율. 가중치는 런타임 값이고 params의 `mpc_w_*`로 바꿀 수 있습니다. 기본값: `w_n` 30, `w_chi` 4, `w_v` 8, `w_r` 0.2, `w_ddelta` 10, `w_dfx` 0.02, 종단 ×2.
- 곡률: 노드마다 `kappa0 + dkappa·(s − s_hat)`. 직전 계획이 예측한 그 노드의 진행거리 근처에서 선형화합니다.
- 소프트 제약(L1 + 작은 L2 슬랙):
  - 코리도 `(n − c)/hw ∈ [−1, 1]`.
  - 축별 마찰 타원 사용률 ≤ `lam²`. 기본 `lam = 1.0`.
  - 앞·뒤 슬립각 ≤ `alim`. 기본값은 v0·v1 적합 피크 슬립각 중 작은 값입니다(값은 적합 계수라 싣지 않음).
  - 구동 출력 ≤ `p_drive`.
  - 조향각·`Fx` 범위.
  - 입력 변화율은 하드 제약입니다.
- 한계값은 한계 모델들 중 작은 값(min)입니다. A3부터 기본 한계 모델은 명목 모델 자신이고(`LAPLAB_MPC_LIMIT_MODELS`에 `;`로 모델을 더하면 그 중 작은 값), 명목 모델은 `driver.py`의 `DEFAULT_MODEL` 한 줄(지금 v2)이나 `LAPLAB_MPC_MODEL`로 바꿉니다. 속도 목표는 경로 드라이버의 프로파일(`PathDriver._profile`)이고, `a_lat`은 정상상태 한계 × `mpc_ay_frac`(기본 1.08)로 제한합니다.
- 코리도는 W0의 `course.corridor(path)`를 씁니다(없으면 경로 폭으로 대체). 다음 값을 빼고 씁니다.
  - 콘 중심선에서 차 반폭, 콘 반경 0.12 m, 여유 `mpc_clearance` 0.10 m.
  - 바깥쪽으로 쓸려 나가는 앞 오버행.
  - 노드 간격(약 1 m)이 짧은 슬라롬 게이트를 건너뛰지 않도록, 각 점에서 차체 길이 구간 `[s − (lr + rear), s + (front − lr)]` 안의 가장 좁은 콘 선을 씁니다.
- 외란(offset-free): `vx, vy, r`의 한 스텝 예측 오차를 실제 지난 시간으로 나눈 가속도를 시정수(0.21 / 0.42 / 0.42 s를 `mpc_dist_k`로 나눈 값, 기본 `mpc_dist_k` 0.3이라 0.7 / 1.4 / 1.4 s)로 저역 적분해, 가속도 3개를 런타임 파라미터로 넣습니다. 이득은 `1 − exp(−h/τ)`(`h`는 실제 지난 시간)라 프레임률과 무관합니다(A2, 7절).
- 그립 추정(`mpc_grip_tau` > 0, 기본 1 s; 0이면 끔): 마찰 한계 근처(축 마찰 타원 사용률 0.7 이상, 가중치가 0.95에서 1)에서 (모델 횡가속 + 횡 외란) / 모델 횡가속으로 그립 배율 하나를 시정수 `mpc_grip_tau`로 추정합니다. 배율은 런타임 마찰 파라미터(`mu_y`, `mu_x` 앞·뒤)에 곱하고, 목표 속도에는 √min(배율, `mpc_grip_vref_max`)를 곱합니다. 기본 상한 1.0이라 추정이 속도를 올리지는 않습니다(1.05로 두면 그립 +5 %·지연 +1에서 콘이 났습니다). 범위는 0.80–1.15입니다.
- 슬립 한계는 적합 피크 × `mpc_alpha_k`(기본 0.9, A2)입니다.
- 시간 격자(비균일, 26 구간, 2.05 s): 1/60 s × 3, 0.05 s × 6, 0.1 s × 17. ERK4는 한 스텝이 0.05 s를 넘지 않게 나눕니다.
- 솔버: SQP_RTI(프레임당 1회 반복, 리셋·인계 직후 5회), PARTIAL_CONDENSING_HPIPM(cond N 6, SPEED 모드, QP 허용오차 1e-4), Levenberg–Marquardt 1e-4.

### 파라미터는 런타임 데이터

적합값(차량 36개, A3의 속도 그립 2개 포함)과 트랙·한계·외란 값(13개), 조향 지연 값(2개, A4)은 모두 노드별 파라미터 `p`(51개)나 런타임 경계입니다. 입력 변화율 한계(`ddelta_max`, `dfx_max`)도 런타임 경계라 액추에이터 프로파일이 풀이마다 바꿉니다(10절). 생성되는 C 코드는 합성 `dynenv.default_params()` 값을 자리표시로만 담고, 빌드 하나로 어떤 모델·코스·시나리오든 씁니다. 게임에서 얻은 수치는 생성 코드에 들어가지 않습니다.

빌드 캐시는 `<저장소>/data/build/acados/<hash>`입니다(`data/`는 git 제외, 358e9d7; `ACAC_BUILD_ROOT`로 바꿀 수 있음). 해시는 정식화 소스, 구조 설정, acados 버전으로 만듭니다. 처음 한 번만 빌드합니다. 빌드는 파일 잠금 아래에서 하고, 컴파일러는 낮은 우선순위로 `-j2`로 돌립니다. 이후에는 `generate=False, build=False`로 불러옵니다. 프로세스마다 솔버를 하나 공유하고, 끝날 때(atexit) DLL을 풀어 줍니다.

## 3. 주행기

- 4 m/s(`mpc_v_on`) 아래에서는 trim 드라이버가 출발을 맡고, 그 위에서 MPC로 넘깁니다. 채점 구간이 끝난 뒤의 정지도 trim이 맡습니다.
- trim은 항상 섀도로 돌아 적분기와 페달 상태가 따뜻합니다.
- 초기 상태는 관측값입니다. bench `est=st`이면 추정기가 지연만큼 앞을 예측한 값입니다. `delta`와 `Fx`는 직전에 실행한 명령을 조향 역다항식과 페달 맵으로 바꾼 값입니다.
- 명령: 계획의 한 프레임 뒤 값에서, 조향은 역다항식(Newton)으로, `Fx`는 DynEnv 파워트레인·브레이크 역맵으로 스로틀/브레이크로 바꿉니다.
- 폴백: 다음 중 하나면 직전 계획의 꼬리(최대 3 프레임)를 쓰고, 그다음 trim으로 넘깁니다. MPC는 섀도로 계속 풀고, 10 프레임 연속 건강하면 돌아옵니다.
  - acados status가 {0, 2}가 아님.
  - 풀이 시간이 예산(`mpc_budget_ms`, 반복당 12 ms)을 넘음.
  - 처음 0.4 s 안에 차량 제약(마찰·슬립·경계·출력)의 슬랙이 0.6을 넘음.
  - NaN.
  - 풀이가 `mpc_deadline_s`(기본 0.1 s, 명령 lease 200 ms의 절반: `contract.SOLVE_DEADLINE_MAX_S`) 안에 돌아오지 않음. 풀이는 솔버의 작업 스레드에서 돌고(ctypes가 GIL을 풀어 줌), 시간을 넘기면 그 인스턴스를 죽음으로 표시하고 해제하지 않습니다. 늦게라도 돌아오면 되살리고, 돌아오지 않으면 arm 전에 올려 둔 예비로 바꿉니다(12.1, 12.5). A2에서 실제로 본 일입니다: 뒤 그립 −5 %에서 차가 크게 미끄러진 상태(뒤 슬립 약 10°, `alim_r` 6°)로 QP를 풀자 최대 반복(status 4)이 두 번 난 뒤 NaN QP가 나왔고, 그다음 호출이 HPIPM 안에서 돌아오지 않아 프로세스가 멈췄습니다. 실패한 풀이 뒤에는 솔버 메모리를 리셋합니다(`reset(reset_qp_solver_mem=True)`). 입력(초기 상태, 파라미터, 초기 추정)이 유한하지 않으면 풀지 않습니다.
  - 뒤 슬립이 `alim_r + mpc_slide_deg`(기본 3°)를 넘는 미끄러짐: 모델 범위 밖이라 풀지 않고 trim에 맡깁니다(`why` = `slide`).

  코리도 슬랙은 폴백 판정에서 뺐습니다. 콘 선을 넘는 계획도 경로로 돌아가는 최선의 길이고, 슬라롬 한가운데에서 trim이 넘겨받으면 오히려 콘을 쳤습니다(아래 5절).
- 프레임 로그: 풀이 시간(acados `time_tot`), `act` 벽시계 시간, status, 슬랙(차량·코리도), 모드(mpc/tail/trim/recover/launch/stop), 폴백 여부, 이유. `summary()`가 모읍니다.

### 지연과 프레임 시간 (`docs/07` §7 측정 반영)

- 게임의 실제 전송 지연은 **1 프레임 + 계산 시간**입니다. 측정 결과 명령은 97 %가 k+1 프레임에 적용됐습니다. DynEnv 모델의 `delay_frames = 2`는 롤아웃 적합이 고른 유효값으로, 컴플라이언스와 이완(relaxation)을 흡수한 값입니다.
- 그래서 지연을 상수로 두지 않았습니다.
  - bench `est=st`에서는 앞단 추정기가 자기 `delay_frames`만큼 예측합니다. DynEnv 평가에서는 모델 값 2를 씁니다.
  - 주행기만 단독으로 쓸 때는 `mpc_est_act`(프레임)를 0 이상으로 주면, 그 지연으로 예측하는 내부 `StateEstimator`를 돌립니다. 게임에서는 1을 권장합니다. 기본 −1은 내부 추정기를 쓰지 않습니다.
- 게임 프레임률은 고정이 아닙니다(160 Hz로 돈 적이 있고, relay는 100 Hz로 발행합니다). 그래서 1/60 s를 가정하지 않습니다. 프레임 주기는 관측 시계(`o.t` 차이)에서 재고, 저역통과한 뒤 [0.25, 4] × 1/60 s로 자릅니다. 이 값을 쓰는 곳은 다음 셋입니다.
  - 워밍스타트 시프트
  - 외란 관측기
  - 명령 샘플 시점
- 조향·타이어 이완 동역학은 아직 모델에 없습니다. 이것은 열린 과제입니다. 지금은 유효 지연 2 프레임이 그 몫을 대신합니다.

## 4. 시간

측정 조건: 게임과 게임 에이전트가 돌고 있는 PC에서, 평가 프로세스를 낮은 우선순위로 돌렸습니다. 게임이 꺼진 상태는 따로 재지 않았습니다. 게임이 켜진 상태의 단일 프로세스 p99(2.4–2.5 ms)가 이미 게임 꺼짐 목표 3 ms 아래입니다. 3 프로세스 동시 실행에서는 가끔 10–26 ms 튀는 값이 나왔습니다. 이때 시간 예산 폴백이 걸렸고, 걸린 프레임은 실행당 최대 0.15 %였습니다.

| 항목 | 값 | 목표 |
|---|---|---|
| 코드 생성 + 컴파일 (`-j2`, 낮은 우선순위) | 8–10 s | < 90 s |
| 솔버 불러오기 (캐시) | 약 1.4 s (프로세스당 1회) | |
| RTI 풀이 p50 / p99 / 최대, 단일 프로세스 (skidpad, endurance) | 1.7 / 2.5 / 3.0 ms, 1.2 / 2.4 / 3.6 ms | p99 < 5 ms (게임 켜짐), < 3 ms (게임 꺼짐) |
| RTI 풀이 p99 / 최대, 3 프로세스 동시 (48개 실행 중 최악) | 3.8 / 25.8 ms | |
| `act` 전체 벽시계 p99 (trim 섀도·참조 포함, 단일 / 3 동시) | 4.6 / 7.4 ms | |

## 5. 결과 (DynEnv, robust.py 12 시나리오, 추정기 `est=st`)

나란히 비교한 기준은 trim입니다. 같은 하네스(`evaluate.py scen`)에서 같은 params, 같은 추정기(`est=st`)로 돌렸습니다. endurance는 `robust.py --cand`(fc=on)로도 다시 돌려 같은 값을 확인했습니다. cost는 시간에 콘 벌점을 더한 값입니다. 슬립 피크는 5 m/s 이상에서 두 앞바퀴 실제 슬립각 평균의 최대값입니다.

**KSAE skidpad** (`FSK-2026-Skidpad`, ksae, clothoid, 모델 v0, params `dyn_robust1/best.json`)

| | 명목 cost (콘) | 12개 평균 cost | 콘 합계 | DNF | 앞 슬립 피크 |
|---|---|---|---|---|---|
| MPC | **20.346 (0)** | 20.36 | **0** | 0 | 8.69° (명목 7.57°) |
| trim (`est=st`) | 20.194 (1) | 20.27 | 18 | 0 | 7.70° |

목표인 "trim_rob1 20.11 대비 0.3 s 이내, 콘 0"을 만족합니다(+0.24 s). 12개 시나리오 모두 콘 0입니다. 슬립 피크 8.69°는 `alim + 2°` 아래입니다.

**Endurance** (`acl_proving_ground-all --event circuit`, params `w0_circuit_trim/trim_fc_a14.json`, 마찰원 프로파일)

| | 모델 | 명목 cost (콘) | 12개 평균 cost | 콘 합계 | DNF | 앞 슬립 피크 |
|---|---|---|---|---|---|---|
| MPC | v1 | 31.908 (0) | **32.42** | **3** | 0 | 7.80° |
| trim+fc (`est=st`) | v1 | 31.848 (0) | 32.86 | 6 | 0 | 11.73° |
| MPC | v0 | 31.937 (0) | **32.45** | **3** | 0 | 7.86° |
| trim+fc (`est=st`) | v0 | 35.681 (2) | 34.71 | 18 | 0 | 12.32° |

- 두 모델 모두 DNF 0입니다.
- 앞 슬립 피크는 7.9° 이하로, `alim + 2°` 안입니다. trim은 11–12°까지 미끄러집니다.
- MPC의 콘은 앞축·전체 그립 −5 %와 지연 +1 프레임 시나리오의 슬라롬에서 나왔습니다.
- MPC를 fc=off(path 드라이버의 경로·프로파일)로 돌리면 명목 랩은 30.99 s로 0.9 s 빠릅니다. 하지만 콘이 시나리오마다 1–2개 나왔습니다(12개 합 14).

**슬라롬에서 고친 것** (명목 endurance, v1)

| 변경 | 결과 |
|---|---|
| 처음 상태 (`w_n` 10, 코리도 슬랙도 폴백 판정에 넣음) | 33.72 (콘 1), 폴백 2.5 %, 풀이 최대 23 ms |
| 폴백 끔 | 35.78 (콘 2): 횡오프셋 진동이 커짐 (+0.9 → −1.3 → +2.1 m) |
| 차체 길이 구간 코리도 | 33.87 (콘 1) |
| `w_n` 30 | 31.90 (콘 0) |
| 코리도 슬랙을 폴백 판정에서 뺌 | 31.90 (콘 0), 폴백 0 % |

**skidpad 속도 맞춤** (명목, v0): 처음에는 21.45 s였습니다. 원의 계획 속도가 `v_ref`보다 0.5 m/s 낮았습니다. 다음 변경을 거쳐 20.35 s가 됐습니다.

- 런타임 가중치 `w_v` 1→8, `w_n` 4→10
- `w_ddelta` 2→10: 인계 직후 조향 채터링으로 슬립 슬랙 폴백이 생기던 것이 없어짐
- 마찰 한계 `lam` 0.98→1.0
- `mpc_ay_frac` 1.08


## 6. 남은 과제

- ~~저그립·지연 시나리오의 슬라롬 콘~~: A2(7절)에서 느린 관측기 + 그립 추정 + 슬립 한계 90 %로 v0 0개, v1 1개(앞 그립 −5 %)로 줄었습니다. 남은 후보는 슬라롬 구간 속도를 코리도 폭에 맞춰 낮추기, 앞·뒤를 따로 보는 그립 추정입니다.
- ~~W0 기준과의 차이~~: W0의 a14 콘 0은 추정기 없이 돈 결과였습니다. `est=st`에서 공정한 trim 기준은 `trim_fc_t8`(W0, `est=st`에서 콘 0)이고, 7.3 벤치에 넣었습니다.
- **조향·타이어 이완 동역학이 없음.** DynEnv 모델의 유효 지연 2 프레임이 그 몫을 대신합니다. 게임에서는 전송 1 프레임에 이완을 따로 모델링하는 쪽이 맞습니다. 그러려면 이완 시정수를 모델 적합(dynfit)에서 함께 뽑아야 합니다.
- ~~외란 관측기 이득이 "프레임당" 값~~: A2에서 시간 기준 이득으로 바꿨습니다.
- **게임 꺼짐 상태의 시간 측정**과 **게임 안 주행**은 하지 않았습니다(이 작업 범위 밖).
- **2차 조향 응답의 정확한 모델**: 11.1은 2차 응답(ωn, ζ)을 시정수 2ζ/ωn인 1차 지연으로 근사합니다. 실차 EPS 식별(`actuator.py ident`) 뒤에 2차 상태(NX 10)가 필요한지 다시 봅니다.
- ~~bench 행에 MPC 요약 노출~~: W0 c20baba에서 들어왔습니다.
- ~~액추에이터 프로파일~~: A3에서 넣었습니다(`MpcDriver.set_actuator`, 10.3). 남은 것은 아래 두 항목입니다.
- ~~조향 지연 상태~~: A4에서 넣었습니다(11.1). EPS의 지연+2차만 있을 때 MPC 콘 22 → 2로, trim(5)보다 낫습니다.
- ~~조향 변화율을 반영한 슬라롬 속도~~: A4에서 넣었습니다(11.2). 변화율 한계만 있을 때 콘 47 → 0입니다.
- ~~단궤도 모델의 속도 그립 항~~: A3에서 넣었고(`mpc_speed_grip`), DynEnv endurance가 나빠져 기본은 끔입니다(10.1).
- ~~t00080 같은 빠른 프로파일에서 MPC 슬랙 폴백~~: 원인은 출발 직후 도달할 수 없는 속도 목표였고, A4의 도달 가능 속도 상한으로 명목 3.3 % → 0.3 %가 됐습니다(11.3). 남은 폴백은 모두 계산 시간(`time`)입니다.
- ~~하네스 요청(A2)~~: 세 가지 모두 main에 들어왔습니다. `EstimatedDriver.commit_executed`가 안쪽 주행기로 전달(ff5e31e), `OnlineRefit`이 `set_path(path, course)`로 새 지도 course를 넘김(ac6a9ff), `drive.py`가 주행 명령을 먼저 보내고 섀도는 전송 직후 `flush_shadows()`에서 돌림(3fcc410, 프레임 로그 `shadow_ms`, `sh_<name>_wall_ms`).


## 7. A2: 관측기, 그립 추정, 벤치

### 7.1 슬라롬 콘과 그립: 전후 비교 (endurance, v0, 12 시나리오, `est=st`, params `trim_fc_a14` + fc)

| 설정 | DNF | 콘 합계 | 12개 평균 cost | 비고 |
|---|---|---|---|---|
| A1 기본 (관측기 프레임당 이득) | 0 | 3 | 32.45 | 그립 −5 %, 앞 −5 %, 지연 +1에서 콘 |
| 시간 기준 관측기, `mpc_dist_k` 1 | 0 | 4 | 32.62 | 같은 동작(시정수만 시간 기준) |
| `mpc_dist_k` 0.5 | 0 | 3 | 32.44 | |
| `mpc_dist_k` 0.3 | **1** | 0 | — | 뒤 그립 −5 %: 빠른 코너에서 뒤가 빠져 스핀. 그 상태의 QP가 멈춤(3절 감시로 해결) |
| `mpc_dist_k` 1 + 그립 추정 | 0 | 3 | 32.46 | |
| `mpc_dist_k` 0.3 + 그립 추정 | **1** | 1 | — | 뒤 그립 −5 % 스핀은 그대로 |
| `mpc_dist_k` 0.3 + 그립 추정 + `mpc_alpha_k` 0.9 (E) | 0 | 0 | 31.97 | 앞 슬립 피크 7.04° |
| E + 그립 추정이 속도를 올리지 않음 (`mpc_grip_vref_max` 1.0) = **새 기본값** | 0 | **0** | **32.06** | 앞 슬립 피크 7.04° |

v1과 skidpad에서 같은 비교(12 시나리오):

| 코스, 모델 | A1 기본 | `mpc_dist_k` 1 (시간 기준) | E | 새 기본값 |
|---|---|---|---|---|
| endurance v1: DNF / 콘 / 평균 | 0 / 3 / 32.42 | 0 / 2 / 32.25 | 0 / 3 / 32.24 | 0 / 1 (앞 그립 −5 %)¹ |
| skidpad v0 (FSK, `dyn_robust1`): DNF / 콘 / 평균 | 0 / 0 / 20.36 | — | 0 / 0 / 20.35 | 벤치 7.3 |

¹ E에서 콘이 난 세 시나리오(앞 그립 −5 %, 뒤 그립 +5 %, 지연 +1)만 다시 돌린 값입니다. 뒤 +5 %와 지연 +1은 그립 추정이 1을 넘어 목표 속도를 올린 탓이었고, 상한 1.0으로 없어졌습니다. 앞 그립 −5 %의 슬라롬 콘 하나는 남았습니다. 전체 12개는 7.3 벤치의 model 조건에 들어 있습니다.

- **주의 (C1, `docs/03` §8 끝):** 지금 DynEnv의 endurance는 게임을 예측하지 못합니다. 게임 DNF 위치가 3번에 1번만 재현됐고, DynEnv의 앞 슬립이 게임의 약 2배이며, 고속 그립을 낮게 봅니다. 그래서 endurance 숫자는 설정끼리의 상대 비교로만 쓰고, 판단은 skidpad에 더 무게를 둡니다.

- 슬라롬 콘의 원인은 외란 관측기의 위상 지연이었습니다. 시정수 0.2–0.4 s의 관측기가 슬라롬(주기 약 2 s)의 과도 모델 오차를 따라가며 횡 외란이 ±0.6 m/s²로 흔들렸고, 이것이 늦게 되먹여져 횡오프셋 진동이 커졌습니다(+0.9 → −1.3 → +1.9 m). 관측기를 3배 느리게(`mpc_dist_k` 0.3) 하면 저그립 슬라롬 콘이 없어집니다.
- 느린 관측기는 뒤 그립 저하를 늦게 잡아 빠른 코너에서 스핀을 냈습니다. 그립 추정만으로는 막지 못했습니다(앞·뒤 하나의 배율이라 뒤만의 저하를 덜 봅니다). 뒤 슬립 한계를 피크의 90 %로(`mpc_alpha_k` 0.9) 낮추면 막힙니다. 마찰 타원 `lam` 0.97도 막지만 명목이 0.04 s 더 느립니다.

### 7.2 바꾼 것

- **외란 관측기 이득을 시간 기준으로**: `a = 1 − exp(−h·k/τ)`, `h`는 관측 시계로 잰 실제 프레임 간격, `τ` = 0.21 / 0.42 / 0.42 s, `k` = `mpc_dist_k`. 감쇠도 `exp(−h/0.33 s)`. 60 Hz와 160 Hz에서 같은 0.5 s 계단 응답을 내는지 단위 테스트로 확인합니다(`TestDriverTiming`).
- **그립 추정** (2절): 런타임 마찰 파라미터에 곱하는 배율 하나. 빌드를 바꾸지 않습니다.
- **기본값**: `mpc_dist_k` 0.3, `mpc_grip_tau` 1 s, `mpc_grip_vref_max` 1.0, `mpc_alpha_k` 0.9. 명목 랩 비용은 skidpad 20.32 s(이전 20.35), endurance v0 31.98 s(이전 31.94)로 거의 같습니다.
- **미끄러짐에서 풀지 않음, 솔버 감시** (3절 폴백): A2 탐색 중 HPIPM이 NaN QP에서 돌아오지 않아 평가 프로세스가 멈춘 일이 있었습니다. 지금은 그 시나리오가 `slide` 폴백(trim)으로 끝까지 갑니다. 게임에서 이런 멈춤은 차가 마지막 명령을 계속 받는 것과 같으므로, 감시 시간을 G1에서는 0.06 s로 줄입니다(8절).
- **섀도로 돌 때 실행된 명령을 받음**: MPC 주행기에 `external_commit` / `commit_executed(cmd)`를 두었습니다. `drive.py`가 같은 추정기를 공유하는 섀도에 매 프레임 실제로 보낸 명령을 넘기면, MPC는 자기 명령 대신 그 명령을 `delta`·`Fx` 초기 상태와 내부 추정기에 씁니다. 섀도 MPC가 trim이 실제로 한 조향에서 출발하므로, 섀도 단계의 일치도가 인계 후 동작을 더 잘 예측합니다.
- **`set_path`**: 온라인 지도 재적합(`perception.OnlineRefit`, bench의 perc 조건)이 주행 중 경로를 바꾸면 참조(곡률·코리도·속도 목표)와 trim 섀도를 새 경로로 다시 만듭니다. 계획은 차의 진행거리 기준 상대값이라 워밍스타트로 그대로 씁니다. 처음 벤치는 이것이 없어 perc 조건에서 멈췄습니다.
- `summary()`에 폴백 이유별 프레임 수(`why`)를 넣었습니다.
- **폴백 조향 슬루** (`mpc_fb_slew`, 기본 1): trim으로 넘긴 프레임에서 바퀴 각 변화를 `mpc_fb_slew × ddelta_max × 프레임 간격`으로 제한합니다. 인계 순간 조향이 튀지 않게 하려는 것이고, 프레임 로그에 `slew`로 남습니다.
- **NaN QP에서 솔버 은퇴** (7.4): NaN QP 다음 호출을 하지 않고 그 인스턴스를 버립니다.
- `evaluate.py fit`이 주행기와 같은 캐시를 만들게 했습니다(슬롯 전에 미리 적합).

### 7.3 벤치: MPC 대 trim, 같은 추정기 (`est=st`), DynEnv v1

`bench.py`, standard + latency + estimator 스위트의 합집합 39개 조건, 확률 조건은 시드 100–102(튜닝에 쓰지 않은 시드), 워커 2개. 모든 후보가 `est=st`입니다. DynEnv 평가에서 추정기의 지연은 모델 값(v1: 유효 2 프레임)이고, `est_delay`는 주지 않았습니다(게임용 `est_delay=1`은 8절). 결과: `bridge/recordings/bench/a2_mpc_v1/` (`results_merged.json`은 아래 수정 뒤 다시 돌린 real 행 18개를 합친 것).

- skidpad: 게임 맵 KSAE skidpad(`acl_proving_ground-all`, clothoid). trim은 Set C(게임 19.82 s, 콘 0인 params), MPC는 Set C 위에 MPC 설정.
- endurance: `acl_proving_ground-all` circuit, fc on. trim은 `trim_fc_t8`(`est=st` 기준선)과 `trim_fc_a14`(추정기 없이 튜닝됨), MPC는 a14 위에 MPC 설정.

| 후보 | 실행 | DNF | 콘 합계 | 완주 평균 cost | 명목 cost (콘) | 지연 1→8 프레임 |
|---|---|---|---|---|---|---|
| **MPC skidpad** | 65 | **3** (real high) | **33** | 20.28 | **19.95 (0)** | 19.95 → 20.01, 콘 0 |
| trim C skidpad | 65 | 3 (real high) | 166 | 20.34 | 20.08 (2) | 20.08 → 20.23, 매번 콘 2 |
| **MPC endurance** | 38 | **0** | **10** | 32.47 | **31.88 (0)** | 31.88 → 31.93, 콘 0 |
| trim t8 endurance | 38 | 0 | 13 | 35.67 | 34.95 (0) | 34.95 고정, 콘 0 |
| trim a14 endurance | 38 | 0 | 30 | 33.48 | 31.85 (0) | 31.86–33.89, 콘 0–1 |

조건 묶음별 콘(skidpad MPC / trim C): model 0 / 18, 위치 잡음 loc 19 / 71, 부분 잡음 8 / 43, 지각 perc 0 / 3, 실제적 real 6 / 3, 지연 0 / 22. endurance(MPC / t8 / a14): model 1 / 0 / 6, loc 8 / 8 / 11, 부분 잡음 1 / 5 / 7, 지연 0 / 0 / 6.

수용 기준:
- **DNF 비율 ≤ trim+st**: skidpad 3/65 = 3/65, endurance 0 = 0. 충족. 세 DNF는 모두 real high(지도 콘 14–17개뿐인 고잡음 지각)로 trim도 같은 세 시드에서 출발 13 m 안에 코스를 벗어납니다.
- **지연 1→8 프레임에서 절벽 없음**: MPC는 skidpad +0.06 s, endurance +0.05 s, 콘 0. 충족.
- **명목 폴백 < 1 %**: 두 코스 모두 0 %. 충족. 전체 실행에서 skidpad는 중앙값 0 %, 평균 1.7 %, 1 %를 넘은 실행 7개(loc high·real 조건, 이유는 거의 차량 제약 슬랙). 솔버 멈춤은 real high s100 출발 직후 1번이었고, 감시가 잡아 trim으로 넘겼습니다. endurance는 모든 실행에서 0 %.
- 풀이 시간 p99: endurance 최대 2.2 ms, skidpad 대부분 2–3 ms(잡음 큰 실행 하나에서 27 ms).

처음 실행에서 MPC skidpad는 real 조건에서 DNF 11개였습니다. 원인은 `set_path`가 투영 힌트를 지운 것이었습니다. skidpad 경로는 원을 두 번씩 돌기 때문에 전역 탐색이 첫 번째 원으로 뛰었고, 진행거리가 되돌아가 랩을 다시 돌거나(진행 272 m) 그 상태에서 QP가 멈췄습니다. 힌트를 새 경로의 같은 진행거리로 옮기도록 고친 뒤 real 18개를 다시 돌린 값이 위 표입니다(real low·mid 전부 완주).

해석: skidpad(게임 예측력이 더 믿을 만한 쪽)에서 MPC는 명목에서 0.13 s 빠르고, 콘이 trim의 1/5입니다. 위치 잡음에는 둘 다 약하지만 MPC가 덜 칩니다. real 조건(온라인 지도 + 위치·지각 잡음)에서만 MPC 평균이 0.33 s 느리고 콘이 조금 더 많습니다. endurance 숫자는 C1의 경고대로 상대 비교로만 봅니다. 같은 추정기에서 공정한 기준인 t8 대비 MPC는 2.8 s 빠르고 콘이 비슷하거나 적습니다.

### 7.4 같은 벤치, DynEnv v2 (C2의 구조 모델, 9778593)

v2는 전송 지연 1 프레임 + 조향 컴플라이언스, 속도에 따른 그립을 물리 항으로 가집니다. 그래서 `est=st`가 모델 지연 1 프레임으로 예측하고, 이것이 게임에서 쓸 `est_delay=1`과 같은 설정입니다. MPC 내부 모델도 v2로 적합하고(`LAPLAB_MPC_MODEL`), 한계값은 v2와 v1 중 작은 값입니다. 후보, 조건, 시드는 7.3과 같습니다. 결과: `bridge/recordings/bench/a2_mpc_v2/`.

| 후보 | 실행 | DNF | 콘 합계 | 완주 평균 cost | 명목 cost (콘) | 지연 1→8 프레임 |
|---|---|---|---|---|---|---|
| **MPC skidpad** | 65 | 3 (real high) | **36** | 20.01 | **19.67 (0)** | 19.66 → 19.67, 콘 0 |
| trim C skidpad | 65 | 3 (real high) | 150 | 19.98 | 19.78 (2) | 19.60–19.78, 콘 0–2 |
| MPC endurance | 38 | 0 | 10 | 32.55 | 31.94 (0) | 31.95 → 32.01, 콘 0 |
| trim t8 endurance | 38 | 0 | 11 | 35.55 | 34.94 (0) | 34.94 고정, 콘 0 |
| trim a14 endurance | 38 | 0 | 10 | 32.33 | 31.76 (0) | 31.77 → 31.79, 콘 0 |

- 수용 기준은 v2에서도 충족합니다: DNF는 trim과 같고(skidpad 3 = 3, endurance 0), 지연 1→8 프레임에서 절벽이 없고, 명목 폴백은 두 코스 모두 0 %입니다.
- skidpad: MPC 명목이 trim C보다 0.11 s 빠르고, 콘이 1/4입니다(model 0 / 17, loc 18 / 69). real 조건에서는 trim이 평균 0.49 s 빠르고 콘이 적습니다(6 / 1).
- endurance: v2에서는 추정기 지연이 맞아서 a14가 `est=st`에서도 model 조건 콘 0입니다. MPC는 그립 −5 %, 앞 그립 −5 %, 지연 +1에서 슬라롬 콘이 하나씩 다시 나왔고(v1 새 기본값에서는 1개), 평균이 a14보다 0.22 s 느립니다. 즉 v2 endurance에서 MPC는 a14보다 낫지 않습니다. C1·C2의 경고대로 v2도 endurance DNF를 과대 예측하고(정밀도 0.21) 앞 슬립이 게임의 1.7–2.2배라, 이 차이를 게임 예측으로 읽지는 않습니다.
- 솔버 멈춤: v2에서 2번(skidpad real high 출발, endurance loc high s102). 둘 다 실패한 QP 바로 뒤였고(앞서 본 경우와 endurance 경우는 NaN QP, status 1), 감시가 잡아 trim이 넘겨받았습니다(endurance는 완주). 멈춘 호출은 HPIPM 안에서 코어 하나를 계속 돌리므로, 이제는 NaN QP가 나오면 그 인스턴스를 그 자리에서 은퇴시키고(다음 호출을 하지 않음) 에피소드 끝까지 trim, 다음 리셋에 새 인스턴스를 씁니다. 은퇴한 인스턴스는 안에 걸린 호출이 없으므로 해제됩니다.

### 7.5 단궤도 모델을 v2로 다시 적합 (컴플라이언스 상태가 필요한가)

`evaluate.py fit`으로 v2를 증류했습니다(캐시: `bridge/recordings/models/mpc/`). 적합 지표(1 s 개루프, 같은 66개 조작):

| 증류 대상 | 1 s 요 각 오차 p90 | 요레이트 p90 | 위치 p90 | 정상 횡가속 오차 평균 / p90 |
|---|---|---|---|---|
| v1 | 1.70° | 2.39 °/s | 0.24 m | 0.16 / 0.42 m/s² |
| v2 | 2.46° | 2.73 °/s | 0.33 m | 0.21 / 0.61 m/s² |
| v2, 컴플라이언스 뺌 | 2.46° | 2.73 °/s | 0.33 m | 0.21 / 0.61 |
| v2, 이완 길이 뺌 | 2.46° | 3.08 °/s | 0.33 m | 0.21 / 0.60 |
| v2, 속도별 그립 뺌 | 1.69° | 2.26 °/s | 0.22 m | 0.16 / 0.42 |

- v2에서 단궤도 모델이 나빠진 이유는 **속도에 따른 그립**입니다. 단궤도 모델에는 이 항이 없어서 고속 한계를 낮게 봅니다(21 m/s에서 정상 한계 15.4 대 v2 16.0 m/s², 속도가 높을수록 차이가 커짐). 이완 길이는 단궤도 적합이 대부분 흡수합니다. A3에서 단궤도 타이어에 v2와 같은 꼴의 속도 그립 항을 런타임 파라미터로 넣었습니다(10절).
- 증류용 시뮬레이션은 실제 바퀴 각을 입력으로 기록하므로 컴플라이언스는 적합 지표에 보이지 않습니다. 그래서 폐루프로 따로 쟀습니다. 환경(DynEnv v2)의 컴플라이언스 시정수만 바꾸고, MPC는 그대로(컴플라이언스 상태 없음) 돌렸습니다. 4개 시나리오(명목, 지연 +1, 그립 −5 %, 앞 그립 −5 %):

  | 환경 컴플라이언스 τ | skidpad 평균 (콘) | endurance, t00080 params, 평균 (콘) |
  |---|---|---|
  | 0 | 19.89 (0) | 31.45 (4) |
  | v2 적합값 (약 0.8 프레임) | 19.91 (0) | 32.01 (5) |
  | 적합값의 3배 | 19.96 (0) | 37.31 (15) |

  적합값에서는 skidpad가 0.02 s, endurance가 콘 하나 차이라, **지금은 컴플라이언스 상태 없이** 갑니다. 다만 공격적인 속도 프로파일의 슬라롬에서 3배가 되면 콘이 크게 늘어 민감도가 가파릅니다. 게임의 실제 조향 액추에이터(EPS 프로파일, 아래 6절 액추에이터 항목)가 이보다 느리면 단궤도 모델에 1차 조향 지연 상태를 넣어야 합니다(NX 8→9, 빌드 하나 다시).

### 7.6 G1 구성 그대로 (DynEnv v2)

게임에서 trim은 추정기 없이 튜닝·주행됐습니다(skidpad 세트 C 19.82 s, endurance `map_circuit_trim1` t00080 28.35 s, 둘 다 콘 0). 그래서 G1의 trim은 게임에서 달린 그대로(추정기 없음) 두고, MPC는 자기 내부 추정기(`mpc_est_act` 1 = 전송 1 프레임, 모델은 v2)를 씁니다. 이 구성이면 섀도가 원시 관측을 받는 MPC 주행기 자체라서 `drive.py`가 실제 보낸 명령을 `commit_executed`로 바로 넘깁니다. ff5e31e 이후로는 MPC가 bench 추정기(`est=st`)를 따로 써도 실행 명령이 안쪽 MPC까지 전달되므로, 두 방식 모두 됩니다(내부 추정기와 `est=st`는 7.6에서 같은 결과). 결과: `bridge/recordings/bench/a2_g1_v2/`, 39개 조건.

| 후보 | DNF | 콘 | 완주 평균 | 명목 (콘) | 명목 폴백 |
|---|---|---|---|---|---|
| MPC skidpad, 내부 추정기 | 3 (real high) | 35 | 20.01 | 19.67 (0) | 0 % |
| trim C skidpad, 추정기 없음 | 9 | 231 | 20.58 | 19.54 (0) | — |
| MPC endurance, t00080 params, 내부 추정기 | 0 | 52 | 32.08 | 31.24 (1) | 2.9 % |
| MPC endurance, t00080 params, `est=st` | 0 | 54 | 32.18 | 31.24 (1) | 2.9 % |
| trim t00080, 추정기 없음 | 0 | 501 | 69.64 | 35.23 (3) | — |
| trim t00080, `est=st` | 0 | 106 | 35.18 | 32.87 (2) | — |

- 내부 추정기와 bench `est=st`는 같은 결과입니다(같은 단궤도 예측, 같은 1 프레임).
- 추정기 없는 trim C는 DynEnv에서 위치 지연 4 프레임부터 무너집니다(5f 콘 18, 7–8f DNF). MPC는 1→8 프레임에 0.01 s.
- t00080은 게임에서 28.35 s, 콘 0인데 DynEnv v2에서는 명목 35.2 s에 콘 3, 지연·그립 조건에서 크게 무너집니다. 게임은 횡가속 19.3 m/s²을 견디는데 v2의 정상 한계는 그보다 낮습니다. **endurance는 DynEnv가 게임을 과소평가하는 영역**이라, 이 표의 endurance 숫자는 판단에 쓰지 않습니다.
- t00080 params 위의 MPC는 명목에서 차량 제약 슬랙 폴백이 2.9 %라 수용 기준(1 %)을 넘습니다(MPC는 횡가속을 모델 한계 × 1.08로 자르므로 t00080의 빠른 프로파일과 계속 부딪힘). a14 params 위의 MPC는 v1·v2 모두 폴백 0 %입니다. 그래서 **G1 endurance MPC는 a14 params**로 하고, 비교 기준 trim은 t00080(게임 최고)으로 둡니다. 첫 슬롯은 안전 확인이 목적이고, MPC가 28.35 s보다 느린 것은 예상된 결과입니다.

## 8. G1: 첫 MPC 게임 슬롯 프로토콜

게임은 이 작업에서 몰지 않았습니다. 아래는 슬롯을 받으면 그대로 돌릴 절차입니다. 모든 명령은 PowerShell, 저장소 루트에서 실행합니다.

### 준비

- relay가 돌고, 게임은 ACL Proving Ground `all` 맵 Practice에 차가 서 있어야 합니다. `bridge/recordings/.game.lock`이 비어 있어야 합니다(`drive.py`가 잡고, 끝나면 풉니다).
- 오프라인 작업은 낮은 우선순위로 워커 2개 이하로 줄입니다. 게임 PC에서 MPC 풀이 p99는 2.5 ms 정도(4절)입니다.
- 모델: MPC 내부 모델은 v2로 적합합니다. G1(9절)은 아래 환경 변수 두 줄로 돌렸습니다(한계 v2·v1 중 작은 값). A3부터는 v2가 코드 기본값이고 한계도 v2 자신이라 환경 변수 없이 마지막 줄(적합 캐시 만들기)만 돌리면 됩니다.
  ```powershell
  # G1 (ce0ad5a 이전 코드)
  $env:LAPLAB_MPC_MODEL = "bridge/recordings/models/ucm_2016_dyn_v2.json"
  $env:LAPLAB_MPC_LIMIT_MODELS = "bridge/recordings/models/ucm_2016_dyn_v2.json;bridge/recordings/models/ucm_2016_dyn_v1.json"
  # A3 이후: 기본 모델(driver.py DEFAULT_MODEL)과 그 한계로 적합 캐시만
  pixi run python apps/laplab/mpc/evaluate.py fit --models driver
  pixi run python apps/laplab/mpc/evaluate.py fit --models driver --speed-grip   # mpc_speed_grip 1 회차가 있으면
  ```
  캐시가 없으면 첫 프레임에서 30–60 s 적합이 돕니다. 모델을 바꿀 때(예: C2의 v3)는 `apps/laplab/mpc/driver.py`의 `DEFAULT_MODEL = "ucm_2016_dyn_v2.json"` 한 줄을 고치거나, 코드를 고치지 않고 `$env:LAPLAB_MPC_MODEL`을 새 JSON으로 두고 같은 `fit --models driver`를 돌립니다.
- 추정기: trim은 게임에서 튜닝·주행한 그대로 **추정기 없음**. MPC는 bench 추정기 없이 **내부 추정기**(`mpc_est_act` 1: 전송 1 프레임만큼 v2 단궤도로 예측)를 씁니다(7.6). 둘 다 `est=` 토큰이 없으므로 섀도는 원시 관측을 받고, 섀도 MPC는 `drive.py`가 보낸 trim 명령을 `commit_executed`로 받아 다음 계획의 `delta`, `Fx`와 내부 추정기 이력에 씁니다.
- 파라미터 파일(`bridge/recordings/mpc/g1/`, git 제외):
  - `skid_C.json`: skidpad 세트 C(`map_skid_dynrob1/best.json`, 게임 19.82 s, 콘 0).
  - `skid_mpc.json`: 세트 C + MPC 기본값 + 아래 안전 설정 + `mpc_est_act` 1. `skid_mpc_v90.json`: 같은 것에 `mpc_v_scale` 0.9.
  - `endu_trim.json`: `map_circuit_trim1` t00080(`best_t00080_replayed.json`, 게임 28.35 s, 콘 0).
  - `endu_mpc.json`, `endu_mpc_v90.json`: `trim_fc_a14` + 같은 MPC 설정(7.6: t00080 params 위의 MPC는 DynEnv 명목 폴백 2.9 %).

### 안전·폴백 설정 (MPC params)

| 키 | 값 | 이유 |
|---|---|---|
| `mpc_budget_ms` | 8 | 160 Hz 프레임(6.25 ms)에도 계산이 프레임 하나를 넘지 않게. 넘으면 꼬리 3 프레임 뒤 trim |
| `mpc_deadline_s` | 0.1 | 풀이가 이 시간 안에 안 돌아오면 그 솔버를 죽음으로 표시하고 trim. 늦게 돌아오면 되살림, 아니면 예비(12.5). lease의 절반이 상한(ROS에서 더 크면 drive.py가 거부) |
| `mpc_slide_deg` | 3 | 뒤 슬립이 `alim_r + 3°`를 넘는 미끄러짐에서는 풀지 않고 trim |
| `mpc_est_act` | 1 | 내부 추정기, 전송 1 프레임 |
| `mpc_fb_slew` | 1 (기본) | trim으로 넘길 때 바퀴 각 변화율을 MPC의 한계(`ddelta_max`)로 제한 |
| `mpc_slack_max` | 0.6 | 차량 제약(마찰·슬립) 슬랙이 처음 0.4 s 안에서 크면 폴백 |
| `mpc_v_on` | 4 | 출발은 trim(게임 출발 상태 고정 포함) |
| `mpc_v_scale` | 0.9 → 1.0 | 이벤트마다 첫 MPC 에피소드는 목표 속도 90 % |
| `mpc_lam` | 1.0 | DynEnv와 같음. 게임 앞 슬립이 DynEnv의 절반 정도(C1)라 여유가 있음 |
| `mpc_dist_k` / `mpc_grip_tau` / `mpc_alpha_k` | 0.3 / 1 / 0.9 (기본값, 7절) | 느린 외란 관측기, 그립 추정, 슬립 한계 90 % |

- `drive.py`는 주행 명령을 먼저 보내고 섀도는 전송 직후에 돌립니다(3fcc410). 그래서 1단계에서 섀도 MPC 계산(`act` 벽시계 p99 약 4–5 ms)이 trim의 지연에 더해지지 않습니다. 다만 섀도가 다음 프레임 전에 끝나야 하므로 `shadow_ms`를 봅니다(아래 넘어가는 조건).
- 사람이 개입하면 `drive.py`가 멈춥니다(종료 코드 2). 시계 정지·프레임 끊김은 에피소드를 다시 돕니다.
- **멈추는 기준:** MPC 주행 에피소드에서 콘 2개 이상, 폴백 비율 5 % 이상, 또는 앞 슬립 피크가 trim보다 3° 이상 크면 그 이벤트의 MPC 주행을 그만두고 섀도 기록만 남깁니다.

### 1단계: 섀도 (trim 주행, MPC 섀도) — 이벤트마다 3회

```powershell
pixi run python apps/laplab/drive.py --env ros --event skidpad:acl_proving_ground-all:ksae --episodes 3 --cand "name=C,driver=trim,params=bridge/recordings/mpc/g1/skid_C.json,transitions=clothoid" --shadow "name=mpc,driver=mpc.driver:make,params=bridge/recordings/mpc/g1/skid_mpc.json,transitions=clothoid" --record g1_shadow_skid --agent g1
pixi run python apps/laplab/drive.py --env ros --event circuit:acl_proving_ground-all --episodes 3 --cand "name=T,driver=trim,fc=on,params=bridge/recordings/mpc/g1/endu_trim.json" --shadow "name=mpc,driver=mpc.driver:make,fc=on,params=bridge/recordings/mpc/g1/endu_mpc.json" --record g1_shadow_endu --agent g1
```

넘어가는 조건 (프레임 로그 `log__sh_mpc_*`로 확인):
- 섀도 오류 0 (`shadow_errors`), MPC status 0/2가 99 % 이상.
- `sh_mpc_solve_ms` p99 < 5 ms, `sh_mpc_wall_ms` p99 < 8 ms, 프레임의 섀도 전체 시간 `shadow_ms` p95가 프레임 간격(약 16 ms)보다 충분히 작음(결과 줄의 `shadow_ms` 통계).
- 섀도 조향과 실제 조향의 RMSE가 skidpad 원에서 작음(정상 선회에서 두 주행기가 같은 일을 함). 섀도 일치도는 `meta.json`에 있습니다.
- MPC 예측 앞 슬립(`sh_mpc_alpha_f_pred`)과 실제 앞 슬립이 크게 어긋나지 않음.

### 2단계: MPC 주행, trim과 번갈아 — 이벤트마다 4+4회

에피소드 하나씩 번갈아 돕니다(MPC, trim, MPC, trim, ...). 첫 MPC 회차만 `_v90` 파일을 씁니다. MPC 주행 때는 trim을 섀도로 함께 기록합니다.

```powershell
# skidpad: MPC 회차 (i = 1..4; 첫 회차는 skid_mpc_v90.json)
pixi run python apps/laplab/drive.py --env ros --event skidpad:acl_proving_ground-all:ksae --episodes 1 --cand "name=mpc,driver=mpc.driver:make,params=bridge/recordings/mpc/g1/skid_mpc.json,transitions=clothoid" --shadow "name=C,driver=trim,params=bridge/recordings/mpc/g1/skid_C.json,transitions=clothoid" --record g1_skid_mpc_<i> --agent g1
# skidpad: trim 회차
pixi run python apps/laplab/drive.py --env ros --event skidpad:acl_proving_ground-all:ksae --episodes 1 --cand "name=C,driver=trim,params=bridge/recordings/mpc/g1/skid_C.json,transitions=clothoid" --record g1_skid_trim_<i> --agent g1
# endurance: 같은 방식
pixi run python apps/laplab/drive.py --env ros --event circuit:acl_proving_ground-all --episodes 1 --cand "name=mpc,driver=mpc.driver:make,fc=on,params=bridge/recordings/mpc/g1/endu_mpc.json" --shadow "name=T,driver=trim,fc=on,params=bridge/recordings/mpc/g1/endu_trim.json" --record g1_endu_mpc_<i> --agent g1
pixi run python apps/laplab/drive.py --env ros --event circuit:acl_proving_ground-all --episodes 1 --cand "name=T,driver=trim,fc=on,params=bridge/recordings/mpc/g1/endu_trim.json" --record g1_endu_trim_<i> --agent g1
```

### 기록할 것

- `drive.py` 결과 줄(시간, 콘, 바퀴 시간, DNF 이유, `shadow_ms` 평균 / p95 / 최대)과 `bridge/recordings/frames/g1_*`(60 Hz 프레임 로그).
- 섀도 시간: `log__shadow_ms`(프레임의 섀도 전체), `log__sh_mpc_wall_ms`, `log__sh_C_wall_ms` / `log__sh_T_wall_ms`.
- MPC 프레임 로그(주행이면 `log__*`, 섀도면 `log__sh_mpc_*`): `solve_ms`, `wall_ms`, `status`, `mode`(mpc/tail/trim/recover/launch/stop), `why`(폴백 이유), `slack`, `corr_slack`, `alpha_f0`, `alpha_f_pred`, `dax`/`day`/`dr`, `grip`, `slew`, `n`, `v_ref`, `vx`. 에피소드 요약 `summary()`의 `why`(폴백 이유별 프레임 수).
- 실제 앞·뒤 슬립각(바퀴 신호). MPC 내부 추정기는 프레임 로그에 따로 남지 않으므로, 오프라인에서 같은 기록으로 다시 돌려 봅니다.
- 슬롯 뒤 오프라인: 같은 기록으로 DynEnv 재현(`gapeval.py`)과, MPC 내부 모델의 1초 예측 오차(게임 vs v2).

## 9. G1 결과 (2026-12-03, 게임)

8절 절차와 파일 그대로 돌렸습니다(ce0ad5a, `LAPLAB_MPC_MODEL` v2, 한계 v2·v1). relay는 03b8e85(1 kHz poll, `docs/07` §7 `lat_game3`), ucm_2016, ACL Proving Ground `all`, 60 FPS 제한. 슬롯 동안 다른 작업의 오프라인 워커 약 10개(BelowNormal)가 CPU 16스레드의 약 97 %를 쓰고 있었으므로, 아래 풀이 시간에는 그 부하가 들어 있습니다. 기록: `bridge/recordings/frames/g1_*`(git 제외). DNF와 사람 개입은 한 번도 없었습니다.

### 9.1 1단계: 섀도 (trim 주행, MPC 섀도, 3회씩)

| 이벤트 | trim 시간 (콘) | MPC solve ms p50 / p99 / 최대 | MPC wall p99 | MPC 폴백 (이유) | 섀도 조향 RMSE | `shadow_ms` p95 | 건너뛴 프레임 |
|---|---|---|---|---|---|---|---|
| skidpad, 세트 C | 18.76 / 18.76 / 18.76 s (10 / 12 / 10) | 1.7–1.9 / 2.6–3.6 / 9.5 | 5.1–6.8 ms | 0, 0, 13 프레임 (slack 4 + 꼬리·복귀) | 0.076–0.081 | 4.7–5.5 ms | 0, 2, 0 |
| endurance, t00080 | 28.35 / 28.34 / 28.35 s (0) | 1.3–1.5 / 2.4–3.5 / 22.3 | 8.4 / 5.6 / 5.4 ms | 3 / 0 / 2 프레임 (모두 `time`) | 0.047–0.048 | 4.6–6.1 ms | 4, 2, 0 |

- 섀도 오류 0, status 0/2가 아닌 프레임 0(status −1은 출발 trim 구간). solve p99 < 5 ms 충족. wall p99는 endurance 첫 회만 8.4 ms로 8 ms를 넘었습니다(부하 스파이크, solve 22 ms 한 번은 감시가 `time` 폴백 3프레임으로 처리). 섀도는 명령을 보낸 뒤에 돌므로(3fcc410) trim 지연에 더해지지 않습니다.
- **skidpad 원에서 MPC가 trim보다 조향을 12–14 % 덜 줍니다**(정규화 조향, 오른쪽 원 −0.369 대 −0.417, 왼쪽 0.347 대 0.405). 두 원이 상쇄되어 평균 차이는 −0.005이고, 직선 부분 RMSE는 0.027입니다. MPC의 현재 앞 슬립 추정(`alpha_f0` 중앙값 5.7°)은 게임(5.5°)과 맞지만, 다음 프레임 계획의 앞 슬립(`alpha_f_pred`)은 4.0°입니다. 즉 MPC는 trim의 작동점보다 덜 꺾고 조금 느린 선회를 원합니다. 외란 관측기는 원에서 `dr` −0.44 rad/s², 그립 추정 1.09(속도 목표는 상한 1.0).
- endurance의 t00080은 앞 슬립 피크 9.4–9.7°, 횡가속 19.3 m/s²로 MPC 계획의 앞 슬립 상한(7.06°)보다 훨씬 위에서 달립니다(7.6에서 MPC를 a14 params로 둔 이유).

### 9.2 2단계: MPC 주행, trim과 번갈아 (4+4회씩, 실행 순서대로)

| 회차 | skidpad 시간 (콘), cost | 앞 / 뒤 슬립 피크 | MPC solve p99 / 최대, 폴백 | endurance 시간 (콘) | 앞 / 뒤 슬립 피크 | MPC solve p99 / 최대, 폴백 |
|---|---|---|---|---|---|---|
| MPC 1 (90 %) | 21.10 (0), 21.10 | 4.5 / 3.4° | 2.6 / 5.0 ms, 0 | 35.15 (0) | 6.4 / 4.9° | 1.9 / 4.2 ms, 0 |
| trim 1 | 18.76 (12), 20.26 | 6.8 / 4.2° | — | 28.34 (0) | 9.4 / 6.3° | — |
| MPC 2 | 19.17 (0), 19.17 | 6.7 / 4.2° | 2.6 / 5.9 ms, 0 | 31.77 (0) | 6.8 / 5.4° | 2.1 / 5.9 ms, 0 |
| trim 2 | 18.76 (12), 20.26 | 6.8 / 4.2° | — | 28.35 (0) | 9.6 / 6.6° | — |
| MPC 3 | 19.18 (0), 19.18 | 6.5 / 4.3° | 3.4 / 5.4 ms, 0 | 31.76 (0) | 6.8 / 5.4° | 2.2 / 6.3 ms, 0 |
| trim 3 | 18.76 (10), 20.01 | 6.7 / 4.2° | — | 28.36 (0) | 9.7 / 6.7° | — |
| MPC 4 | 19.18 (0), 19.18 | 6.4 / 4.2° | 3.7 / 10.5 ms, 1 프레임 (`time`) | 31.77 (0) | 6.8 / 5.4° | 2.1 / 4.2 ms, 0 |
| trim 4 | 18.76 (11), 20.13 | 6.8 / 4.2° | — | 28.35 (0) | 9.7 / 6.6° | — |

- skidpad: MPC는 바퀴 시간 4.77 / 4.74 s, 콘 0이고, trim은 4.666 / 4.663 s에 안쪽 원 콘을 10–12개 스칩니다(KSAE 콘당 0.125 s). cost는 MPC가 약 0.9 s 낫고, 순수 시간은 0.41 s 느립니다. 원 반경·속도는 MPC 8.58 m, 11.22 m/s, trim 8.53 m, 11.38 m/s(경로 반경 8.545 m). 주행 중 MPC의 `alpha_f_pred`(중앙값 5.0°)는 실제(4.7°)와 맞습니다.
- endurance: MPC(a14 params) 31.76–31.77 s, trim t00080 28.34–28.36 s, 둘 다 콘 0. 7.6에서 예상한 대로 MPC가 느립니다. MPC 앞 슬립 피크 6.8°, 횡가속 16.5 m/s²로 t00080(9.6°, 19.3 m/s²)보다 여유가 큽니다.
- 멈추는 기준(콘 2개 이상, 폴백 5 % 이상, 앞 슬립 피크가 trim + 3° 초과)은 한 번도 걸리지 않았습니다. 2단계의 건너뛴 프레임은 MPC·trim 모두 0입니다. MPC 주행 때 trim 섀도의 `shadow_ms` p95는 0.2–0.3 ms입니다.

### 9.3 수용 기준

| 기준 | skidpad | endurance |
|---|---|---|
| DNF 0 | 충족 (0 / 8) | 충족 (0 / 8) |
| 콘 ≤ trim | 충족 (MPC 0, trim 10–12) | 충족 (0 = 0) |
| 풀이 시간 초과 폴백 < 0.5 % 프레임 | 충족 (1 / 5113 = 0.02 %) | 충족 (0 / 8019) |
| 건너뛴 프레임이 trim보다 나쁘지 않음 | 충족 (0 = 0) | 충족 (0 = 0) |

**G1 통과.** 전체 폴백은 skidpad 1 / 5113, endurance 0 / 8019 프레임입니다.

### 9.4 DynEnv v2 예측과 비교 (같은 params, 명목 1회, `g1_dyn_*`)

| 구성 | DynEnv v2: 시간 (콘), 앞 / 뒤 슬립 피크 | 게임 (2단계 평균): 시간 (콘), 앞 / 뒤 슬립 피크 |
|---|---|---|
| MPC skidpad | 19.67 (0), 7.0 / 5.0° | 19.18 (0), 6.5 / 4.2° |
| trim C skidpad | 19.54 (0), 7.6 / 4.4° | 18.76 (10–12), 6.8 / 4.2° |
| MPC endurance (a14) | 31.94 (0), 7.0 / 5.4° | 31.77 (0), 6.8 / 5.4° |
| trim t00080 endurance | 29.23 (3, cost 35.23), 11.9 / 6.8° | 28.35 (0), 9.6 / 6.6° |

- v2는 네 구성 모두 게임보다 느리게 봅니다(MPC skidpad −0.50 s, trim C −0.78 s, MPC endurance −0.17 s, t00080 −0.88 s). 게임 skidpad의 원 속도는 11.2–11.4 m/s, v2는 11.0 m/s(횡가속 게임 15.4, v2 14.4–14.9 m/s²).
- MPC에서는 v2 예측이 맞았습니다: 콘 0, 폴백 0, 순서(skidpad에서 MPC가 trim C보다 순수 시간이 느림). 앞 슬립 피크 과대 예측은 MPC 작동점에서 0.2–0.5°로, C1이 본 약 2배보다 훨씬 작습니다. trim에서는 차이가 큽니다(skidpad 0.8°, t00080 2.3°).
- v2는 trim C의 콘을 예측하지 못했습니다(0 대 10–12). 게임에서 trim C가 v2보다 빠른 원 속도로 안쪽 콘에 1–2 cm 차이로 닿기 때문입니다(아래 1).

### 9.5 관찰과 다음 일

1. **게임의 trim C skidpad가 이전 게임 튜닝(`map_skid_game_fromC`, 08:22, 이전 relay, tune.py)과 다릅니다.** 그때는 바퀴 4.87–4.93 s, 횡가속 14.4, 콘 0이었고, 지금은 4.666 s, 15.4, 콘 10–12입니다. 원 반경은 거의 같고(8.53 대 8.56 m), 원 속도가 올랐습니다(11.38 대 약 10.9 m/s). 콘은 모두 안쪽 원(r 7.62 m) 콘이 차 폭 + 0.12 m 경계에 1–2 cm 들어온 것입니다(|by| 0.81–0.82 m, 경계 0.82 m). 원인 후보: relay 지연이 줄어 바깥으로 밀리는 일이 없어지고 한계 조절기(`k_dv`)가 속도를 덜 깎음, 또는 하네스 차이. endurance t00080은 이전과 같습니다(28.35 s). skidpad의 공정한 trim 기준이 되려면 새 relay에서 trim C를 다시 맞춰야 합니다.
2. **MPC skidpad의 0.41 s**: 섀도에서 조향이 13 % 적고, 주행에서는 반경 +0.05 m, 원 속도 −0.16 m/s로 자리 잡습니다. 단궤도 모델에 없는 속도 그립 항(7.5)과 맞는 방향입니다. `mpc_v_scale` > 1이나 횡가속 상한을 올린 회차로 확인할 수 있습니다.
3. **endurance**: 게임은 v2보다 그립이 높고 MPC는 앞 슬립 6.8°로 여유가 큽니다. 다음은 단궤도에 속도 그립 항을 넣고(7.5) t00080에 가까운 params 위의 MPC입니다(DynEnv에서 차량 제약 슬랙 폴백 2.9 %였던 문제).
4. **시간**: 부하 97 %에서도 solve p99 ≤ 3.7 ms, 주행 중 최대 10.5 ms(폴백 1프레임), 섀도 단계 최대 22 ms 한 번. wall − solve(파이썬 몫)는 프레임당 약 1.7–2 ms입니다.


## 10. A3: 속도 그립 항, 액추에이터 프로파일

DynEnv v2, `est=st`, seed 100. endurance는 20개 조건(명목, 모델 11개, 위치 지연 1–8 프레임), skidpad도 같은 20개입니다. 결과는 `bridge/recordings/bench/a3_*`(git 제외), params는 `bridge/recordings/mpc/a3/`.

### 10.1 속도 그립 항

단궤도 타이어의 횡 최대값에 `(1 + k_vy vx²)`를 곱했습니다(앞·뒤 따로, 런타임 파라미터 `kvy_f`, `kvy_r`, 빌드 하나 다시). 값은 적합하지 않고 DynEnv 모델(format /2)의 속도 그립을 그대로 가져옵니다. 적합하게 두면 공력 하중의 하중 민감도와 맞바뀌고(둘 다 `v²`) 뒤 피크 슬립각이 1° 정도 내려갔습니다. 적합 품질은 1절 표: v2의 1 s 요 각 오차 p90이 2.45°에서 **1.64°**로 v1(1.70°) 아래가 됩니다.

폐루프는 반대입니다(endurance, 20개 조건):

| MPC 모델 | a14 params: 콘, 평균 | 명목 (콘) | t00080 params: 콘, 평균 | 명목 (콘) | t00080 명목 폴백 |
|---|---|---|---|---|---|
| A2 (속도 그립 없음, 한계 v2·v1) | 3, 32.29 | 31.94 (0) | 23, 31.62 | 31.24 (1) | 2.9 % |
| **A3 기본 (`mpc_speed_grip` 0, 한계 v2)** | 3, 32.30 | 31.93 (0) | 30, 31.90 | 30.81 (1) | 3.3 % |
| A3 `mpc_speed_grip` 1 | 12, 33.16 | 31.89 (0) | 47, 33.61 | 32.82 (2) | 3.8 % |

- 다른 변형도 모두 같은 방향이었습니다: `k_vy`를 적합(a14 콘 24), 25 m/s 기동 추가(19), 마찰원 여유 `mpc_lam` 0.97(22), 한계를 v2·v1 중 작은 값으로(a14는 같은 결과, `a_lat` 14가 한계보다 낮음).
- skidpad는 차이가 없습니다(켬 0콘, 평균 19.64 s / 끔 0콘, 19.67 s). 원 속도 11 m/s에서 속도 그립은 2–3 %입니다.
- 그래서 **기본은 끔**이고, 켜려면 params에 `mpc_speed_grip` 1(적합 캐시는 `evaluate.py fit --models driver --speed-grip`)입니다. DynEnv는 게임 endurance를 과소평가하므로(7.6, 9.4) 게임 판단은 게임 회차로 합니다. G1 9.5의 skidpad 0.41 s는 속도 그립보다 속도 목표 상한(정상 한계 × `mpc_ay_frac`, v2 한계 14.4–14.9 대 게임 15.4 m/s²)에 걸린 것으로 보이므로, 다음 게임 회차는 `mpc_ay_frac`·`mpc_v_scale`을 올린 회차가 먼저입니다.

### 10.2 t00080 params의 폴백

모두 명목 폴백 3.3–4.3 %였습니다: 슬립 상한 `mpc_alpha_k` 1.0(콘 34), 횡가속 상한 `mpc_ay_frac` 1.2(56), 속도 그립 + 슬립 상한 1.0(51). 폴백 프레임의 슬랙을 열별로 보면 전부 **앞 슬립 제약**이고, 출발 직후 5–15 m/s에서 계획이 0.1–0.35 s 뒤에 반대 방향으로 조향을 크게 바꾸며(바퀴 각 변화율 3 rad/s 가득) 앞 슬립이 한계(7.2°)의 2–4배가 되는 경우입니다. 고속 그립 문제가 아니라 슬라롬 전환을 그 속도로 할 수 없는 속도 목표 문제라서, 조향 변화율을 반영한 속도 상한(6절)이 맞는 처방입니다.

### 10.3 액추에이터 프로파일 (`set_actuator`)

`actuator.ActuatedDriver`(후보 옵션 `act_profile=<json>`)가 한 번 부르는 `MpcDriver.set_actuator(profile)`:
- 입력 변화율 한계: `actuator.mpc_limits(profile, 모델, v, ay)`를 (v, ay) 격자로 한 번 계산하고(호출당 약 1 ms라 프레임마다 부르지 않음) 풀이마다 현재 v, ay로 보간해 `ddelta_max`, `dfx_max`에 넣습니다(기본값보다 크면 기본값 유지, 2 % 넘게 바뀔 때만 솔버에 씀, `MpcSolver.set_input_bounds`).
- 지연: 프로파일의 조향·페달 지연 프레임을 내부 추정기(`mpc_est_act`) 예측에 더합니다. bench 추정기(`est=st`)로 돌 때는 후보에 `est_delay`(모델 1 + 프로파일)를 줍니다.
- 폴백: trim의 `tr_steer_rate`를 `actuator.trim_steer_rate(profile, v, ay)`로 두고, `steer_prev`는 매 프레임 실제로 실행된 조향입니다(`mpc_fb_slew`도 그대로).
- 위치 동역학(지연 뒤 2차 응답)은 OCP 모델에 없습니다(10.4).

### 10.4 'typical EPS' 행 (`docs/profiles/fs_eps_example.json`, 지어낸 값)

예시 EPS는 조향 변화율 정규화 2.0/s(하중에 따라 줄어듦; 바퀴 각으로 약 0.4–0.5 rad/s, 지금 MPC 기본 3 rad/s의 1/6), 지연 20 ms, 2차(25 rad/s, 감쇠 0.8), 유격입니다. 12개 조건(명목 + 모델 11개), EPS 행은 `est_delay=2`.

| 후보 | 액추에이터 없음: DNF, 콘, 완주 평균 | EPS 전체 | 변화율 한계만 | 지연 + 2차 + 유격만 |
|---|---|---|---|---|
| MPC skidpad (세트 C + MPC) | 0, 0, 19.68 | 0, 0, 19.88 | | |
| trim C skidpad | 0, 19, 19.74 | 2, 95, 21.38 | | |
| MPC endurance (a14) | 0, 3, 32.50 | 0, 74, 45.25 | 0, 47, 39.85 | 0, 23, 36.47 |
| trim a14 endurance | 0, 0, 31.78 | 10, 62, 72.53 | 1, 63, 55.85 | 0, 5, 33.13 |

- MPC는 EPS에서도 DNF 0, 폴백 0 %(skidpad 한 프레임 `time`)입니다. trim은 변화율 포화가 프레임의 24 %(skidpad) / 43 %(endurance)이고 endurance에서 12회 중 10회 이탈합니다. MPC의 포화는 1.6 % / 10.6 %입니다.
- skidpad는 MPC가 +0.2 s로 버팁니다. endurance 슬라롬에서는 MPC도 콘 74개, +13 s입니다.
- 나눠 보면 두 원인이 따로 있습니다. **변화율 한계만**이면 MPC가 trim보다 낫지만(한계를 OCP가 알고 있음) 콘 47개: 속도 목표가 그 변화율로 따라갈 수 없는 슬라롬 속도입니다. **지연 + 2차만**이면 trim이 낫습니다(콘 5 대 23): MPC 모델에 없는 조향 지연이 계획을 어긋나게 합니다. 7.5의 컴플라이언스 3배 민감도와 같은 결과라, **조향 지연 상태가 필요합니다**(6절). 게임의 조향은 거의 이상적이라(9절) G1 구성에는 영향이 없습니다.


## 11. A4: 조향 지연 상태, 속도 상한, 무작위 레이아웃 강건성

방향(2026-12-03 저녁, 사용자): 기록 추격은 그만두고, 실차로 옮겨 갈 강건성과 일반화를 봅니다. 그래서 G1의 skidpad 0.41 s를 좇는 속도 격자는 하지 않았습니다. (참고: 그 가설도 틀렸습니다. 원 속도 11 m/s에서 속도 목표 상한은 v2 정상 한계 × 1.08 = 15.41 m/s²로 세트 C의 `a_lat` 15.08보다 높아 걸리지 않습니다. MPC 속도 목표는 11.35 m/s이고, 게임에서 MPC는 그보다 0.13 m/s 느리게 정착했습니다.)

### 11.1 조향 지연 상태 (NX 8 → 9)

- 상태에 실제 바퀴 각 `delta_a`를 더했습니다. 기존 `delta`는 명령 바퀴 각이고(입력 `delta_dot`의 적분, 변화율 한계는 그대로 이 명령에 걸림), `delta_a`는 `k_lag (delta − delta_a)`로 따라갑니다. 타이어는 `delta + w_lag (delta_a − delta)`를 봅니다.
- `w_lag`, `k_lag`는 런타임 파라미터입니다(`P` 51개, 빌드 하나). `w_lag` 0이면 지연 없는 예전 모델과 같습니다.
- 시정수는 `mpc_steer_tau`로 정합니다. 기본 −1(자동)이면 액추에이터 프로파일의 1차 `tau_s`나 2차 `2ζ/ωn`을 쓰고, 프로파일이 없으면 DynEnv 모델의 조향 컴플라이언스를 씁니다. 0.025 s 미만이면 끕니다. 0.05 s RK4 단계에서 `k_lag h`가 안정 한계(2.8) 안에 들어야 하기 때문입니다. v2 컴플라이언스(약 1 프레임)와 게임 조향은 이 아래라서, 액추에이터가 없으면 지금까지와 같습니다.
- 주행기는 실행된 명령을 같은 1차 지연에 통과시켜 `delta_a`를 추정합니다. 프로파일의 순수 지연은 추정기 몫입니다(`mpc_est_act`, bench는 `est_delay`).

### 11.2 속도 상한 두 가지

- **조향 변화율 상한** (`mpc_rate_frac`, 기본 0.7; 0이면 끔). 경로가 요구하는 바퀴 각 `(L + k_us v²) κ`는 `v (L + k_us v²) |dκ/ds|`의 속도로 바뀝니다(곡률은 차 길이 2 m로 평활). 이것이 변화율 한계 × 0.7을 넘는 곳에서는 속도를 잘라(`v_max` 배열), 감속·가속 패스를 다시 돕니다(`refs.rate_cap`). 한계는 액추에이터 프로파일의 바퀴 각 변화율이고, 없으면 `ddelta_max`(3 rad/s)입니다. 3 rad/s일 때 ACL endurance 경로가 요구하는 최대치는 1.1–1.4 rad/s라 상한이 걸리지 않습니다(액추에이터 없는 행은 그대로).
- **도달 가능 속도 상한** (`mpc_vref_reach`, 기본 1 m/s; 0이면 끔). 경로 속도 프로파일은 플라잉 랩 기준이라, 정지 출발 직후에는 목표가 차가 낼 수 있는 속도보다 훨씬 높습니다(t00080: vx 5–15 m/s에 목표 17–20 m/s). 그러면 계획이 속도를 위해 코리도와 슬립 제약을 버리고, 0.1–0.35 s 뒤에 3 rad/s 반대 조향을 계획해 앞 슬립 슬랙 폴백이 났습니다(10.2). 노드마다 목표를 "현재 속도에서 전개 가속(모델 구동력 − 저항)으로 그 노드 시간에 낼 수 있는 속도 + 1 m/s"로 자릅니다.

### 11.3 결과 (DynEnv v2, `est=st`, 12개 조건 = 명목 + 모델 11개; t00080은 20개 조건)

| 후보 | A3: DNF, 콘, 완주 평균 | **A4** | trim a14 (같은 조건) |
|---|---|---|---|
| MPC endurance, 액추에이터 없음 | 0, 3, 32.50 | 0, 3, 32.51 | 0, 0, 31.78 |
| MPC endurance, EPS 전체 | 0, 74, 45.25 | **0, 0, 34.83** | 10, 62, 72.53 |
| MPC endurance, 변화율 한계만 | 0, 47, 39.85 | **0, 0, 34.95** | 1, 63, 55.85 |
| MPC endurance, 지연 + 2차 + 유격만 | 0, 23, 36.47 | **0, 2, 32.35** | 0, 5, 33.13 |
| 같은 것, 지연 상태 끔 (`mpc_steer_tau` 0) | | 0, 22, 36.31 | |
| EPS 전체, 변화율 상한 끔 (`mpc_rate_frac` 0) | | 0, 56, 41.31 | |
| MPC skidpad, 액추에이터 없음 | 0, 0, 19.68 | 0, 0, 19.69 | trim C: 0, 19, 19.74 |
| MPC skidpad, EPS 전체 | 0, 0, 19.88 | 0, 0, 19.82 | trim C: 2, 95, 21.38 |

- 지연 + 2차만 있을 때 MPC가 이제 trim보다 낫습니다(콘 2 대 5, 32.35 대 33.13 s). 지연 상태를 끄면 A3처럼 콘 22개라, 개선은 지연 상태 몫입니다.
- 변화율 한계가 있을 때는 속도 상한이 콘을 없앱니다. EPS 전체에서 상한을 끄면 콘 56개입니다.
- 액추에이터 없는 행은 바뀌지 않습니다(endurance 콘 3, skidpad 콘 0).
- **t00080 params** (20개 조건): 명목 30.79 s, 콘 1, **폴백 0.3 %**(A3 3.3 %), 평균 0.2 %, 콘 35, DNF 0. 남은 폴백은 모두 `time`(게임 에이전트와 CPU를 나눠 쓴 계산 시간 초과)이고, 슬랙 폴백은 0입니다. a14 params: 콘 4, 평균 32.40, 폴백 0.2 %.
- 결과: `bridge/recordings/bench/a4_eps_v2/`, `a4_t80_v2/`; params `bridge/recordings/mpc/a4/`.



### 11.4 무작위 FS 레이아웃에서의 강건성 (`mpc/randeval.py`)

기록이 아니라 분포를 봅니다: DNF 비율, 회차당 콘, 콘이 난 회차 비율, 폴백 비율, 같은 레이아웃 명목 대비 시간.

- 레이아웃: `tools/trackgen`의 합성 레이아웃(저장소의 생성기, 게임 트랙 데이터 아님)을 `bridge/recordings/tracks_rand/`(git 제외)에 씁니다. `tracks/`는 건드리지 않습니다.
  - endurance 8개(seed 101–108): FS 규정 범위의 무작위 코스(330–480 m, 슬라롬, 헤어핀, 폭 4 m).
  - skidpad 6개(seed 201–206): 규정 형상은 같고 콘 위치만 다릅니다.
  - 모든 콘을 축마다 N(0, 0.10 m)로 옮겼습니다. 콘은 정확히 놓이지 않으므로, 경로는 공칭 형상에서 짜고 차는 실제 콘을 피해야 합니다.
- 실행: `bench.run_job`을 그대로 쓰고, worker 안에서만 `Track.load`·`SkidpadGeometry.load`가 `rand_*` id를 그 폴더에서 읽습니다(bench.py는 건드리지 않음).
- 조건:
  - endurance: 명목, 그립 −5 %, 앞 그립 −5 %, 지연 +1 프레임, 위치 잡음 mid, 위치 지연 4 프레임.
  - skidpad: 명목, 그립 −5 %, 지연 +1, 인지 mid online(콘 검출 → 지도 → 코스 맞춤을 달리면서), real mid, real high(인지 + 위치 잡음 + 바퀴 신호 없음 + 온라인 재적합).
  - 인지 조건은 bench에서 skidpad·accel만 지원합니다.
- 차량 변형: 액추에이터 없음 / EPS 예시 프로파일. 그립·지연 변형은 위 조건에 들어 있습니다.
- 후보와 params(튜닝 없음, ACL용 params 그대로):
  - MPC: A4 기본값, endurance a14, skidpad 세트 C.
  - trim: endurance `trim_fc_a14`, skidpad 세트 C.
  - 모두 `est=st`이고, EPS 회차는 `est_delay=2`입니다.
- 명령:
  ```powershell
  pixi run python apps/laplab/mpc/randeval.py gen --endurance 101-108 --skidpad 201-206 --jitter 0.10
  pixi run python apps/laplab/mpc/randeval.py run --out a4_rand_endu --layouts endu --conds "nominal,grip x0.95,..." --cand "..." --workers 2
  pixi run python apps/laplab/mpc/randeval.py report bridge/recordings/bench/a4_rand_endu/results.json --group
  ```
  전체 명령은 `data/notes/mpc_a4/rand_runs.sh`(git 제외)에 있습니다.

### 11.5 결과: 무작위 레이아웃 (DynEnv v2, 2 worker, 다른 에이전트와 CPU 공유)

**endurance** (레이아웃 8개 × 조건 6개 = 후보당 48회, `bench/a4_rand_endu/`):

| 후보 | DNF | 회차당 콘 평균 / p90 / 최대 | 콘이 난 회차 | 폴백 최대 | 같은 레이아웃 명목 대비 시간 중앙값 (p90) |
|---|---|---|---|---|---|
| MPC | 0 % | 0.25 / 1 / 3 | 19 % | 0.1 % | +0.5 % (+1.5 %) |
| trim a14 | 0 % | 0.44 / 2 / 3 | 23 % | 0 | +0.2 % (+0.7 %) |
| MPC + EPS | **0 %** | 1.33 / 4 / 5 | 46 % | 0.1 % | +0.4 % (+1.1 %) |
| trim a14 + EPS | **62 %** (이탈) | 6.46 / 10 / 15 | 100 % | 0 | |

- 명목 시간은 MPC가 trim보다 레이아웃마다 0.6–2.0 % 느립니다(중앙값 +0.9 %). 기록이 아니라 강건성이 목적이라 이 차이는 그대로 둡니다.
- EPS를 씌우면 MPC는 이탈 없이 10.1 %(8.4–11.1 %) 느려지고, trim은 48회 중 30회 이탈합니다. ACL에서 본 차이(11.3)가 새 레이아웃에서도 유지됩니다.
- 다만 ACL에서 EPS MPC는 콘 0이었는데, 무작위 레이아웃에서는 회차당 1.33개입니다. 콘은 레이아웃 106·108(그리고 102·101)에 몰립니다. 이 레이아웃들은 trim도 콘을 치는 곳이라, 좁은 연속 코너에서 EPS 변화율 상한(0.7)이 아직 느슨한지가 다음 점검 대상입니다.
- MPC 폴백은 슬랙 0회, 계산 시간 초과 8 프레임뿐입니다.

**skidpad** (레이아웃 6개 × 조건 6개 = 후보당 36회, `bench/a4_rand_skid/`):

| 후보 | 명목, 그립 −5 %, 지연 +1 (18회) | 인지 mid online (6회) | real mid (6회) | real high (6회) |
|---|---|---|---|---|
| MPC 세트 C | DNF 0, 콘 0 | DNF 0, 콘 0 | DNF 0, 콘 9, 폴백 중앙값 2.7 % (최대 17 %) | DNF 6 (지도 실패 4) |
| trim C | DNF 0, 콘 0 | DNF 0, 콘 0 | DNF 0, 콘 0 | DNF 4 (모두 지도 실패) |
| MPC + EPS | DNF 1 (hang 뒤 trim), 콘 5 | DNF 0, 콘 0 | DNF 0, 콘 1, 폴백 ≤ 0.1 % | DNF 4 (모두 지도 실패), 콘 25 |
| trim C + EPS | DNF 18/18 | DNF 6/6 | DNF 6/6 | DNF 6/6 |

- **real high의 DNF 대부분은 제어가 아니라 인지 문제입니다.** 레이아웃 203–206에서는 온라인 지도가 엉뚱한 원에 맞춰져(중심 오차 11–13 m, 재적합 2회에서 멈춤) 네 후보 모두 이탈했습니다. 제어기 비교에서는 빼야 하고, 인지 쪽(코스 맞춤의 오맞춤 거부)으로 넘길 결과입니다.
- **MPC는 위치 잡음에 trim보다 약합니다.** real mid(위치 RMS 약 0.6 m, 바퀴 신호 없음)에서 trim C는 콘 0인데, MPC는 레이아웃 201·204에서 슬랙 폴백 17 %와 콘 3·6개를 냈습니다. real high의 201·202에서는 폴백 52–74 %로 이탈했습니다. 흔들리는 상태 추정이 코리도·슬립 제약을 매 프레임 위반하게 만들고, 그때 trim으로 넘어가는 전환이 콘을 칩니다. 같은 조건에서 MPC + EPS(`est_delay` 2, 지연 상태, 변화율 상한)는 real mid 폴백이 0.1 % 이하였습니다. 어느 요소가 효과를 내는지는 아직 나누지 않았습니다.
- **trim C + EPS는 무작위 skidpad에서 한 번도 완주하지 못했습니다**(ACL에서는 12회 중 2회 이탈). 콘 위치가 0.1 m 흔들린 것만으로 경계를 넘습니다.
- **hang**: 무작위 skidpad MPC 72회 중 4회에서 한 번의 계산이 hang 기한을 넘었습니다(CPU 97 % 공유 중). 그 뒤로는 설계대로 에피소드 끝까지 trim으로 가는데, EPS가 있으면 trim이 버티지 못해 이탈 1회가 났습니다. 실차의 계산기도 여유가 없을 수 있으므로, hang 뒤 새 솔버로 MPC를 다시 켜는 복귀 경로가 다음 일입니다.
- 명목 시간: MPC 세트 C가 trim C보다 0.7 % 느리고, EPS는 MPC에 +1.1 %입니다.

정리하면, 액추에이터가 느릴 때(EPS)는 MPC가 trim보다 확실히 강건하고, 위치·인지 잡음이 클 때는 trim이 MPC보다 강건합니다. 실차로 가기 전에 볼 것은 (1) 잡음 상태에서의 MPC 슬랙 폴백(상태 필터나 제약 여유), (2) hang 복귀, (3) 인지 지도의 오맞춤 거부입니다.

### 11.6 G1b: 게임 강건성 확인 (튜닝 격자 없음)

목적은 기록이 아니라 확인입니다. A4 MPC(지연 상태, 속도 상한 두 가지)가 게임에서 G1처럼 안전한지, 가상 액추에이터(EPS 예시 프로파일)를 씌워도 버티는지, t00080 params에서 폴백이 1 % 아래인지 봅니다. 설정은 모두 고정이고 회차 사이에 바꾸지 않습니다.

준비:
- 게임 잠금(`bridge/recordings/.game.lock`)이 비어 있을 때. relay, ACL Proving Ground `all`, Practice. 다른 오프라인 작업은 2 worker 이하.
- 솔버 빌드 캐시가 `<저장소>/data/build/acados`로 옮겨졌고 A4는 정식화가 바뀌었으므로(NX 9), 슬롯 전에 한 번 빌드와 적합 캐시를 만듭니다.
  ```powershell
  pixi run python -c "import sys; sys.path.insert(0, 'apps/laplab'); from mpc.ocp import MpcConfig, ensure_built; print(ensure_built(MpcConfig()))"
  pixi run python apps/laplab/mpc/evaluate.py fit --models driver
  ```
- params(`bridge/recordings/mpc/g1b/`, git 제외): `skid_mpc.json`, `endu_mpc.json`(a14), `skid_C.json`, `endu_trim.json`(t00080)은 G1 파일 그대로이고, `endu_mpc_t80.json`은 t00080 params + G1 안전 설정입니다. A4 기본값(`mpc_steer_tau` −1, `mpc_rate_frac` 0.7, `mpc_vref_reach` 1)은 코드 기본값이라 파일에 없습니다. 게임 조향은 거의 이상적이라 액추에이터 없이는 지연 상태가 꺼지고(v2 컴플라이언스 < 0.025 s), 변화율 상한도 걸리지 않습니다. 게임에서 바뀌는 것은 도달 가능 속도 상한뿐입니다.
- EPS 회차는 `act_profile=docs/profiles/fs_eps_example.json`(지어낸 값)입니다. 액추에이터가 드라이버 바깥에서 명령을 늦추고, MPC는 `set_actuator`로 변화율·지연·지연 상태를 받습니다.

회차 (한 줄 = 한 명령, 모두 `--agent g1b`):

```powershell
# 1. skidpad MPC, 액추에이터 없음, 3회 (G1 19.17-19.18 s, 콘 0과 같은지)
pixi run python apps/laplab/drive.py --env ros --event skidpad:acl_proving_ground-all:ksae --episodes 3 --cand "name=mpc,driver=mpc.driver:make,params=bridge/recordings/mpc/g1b/skid_mpc.json,transitions=clothoid" --record g1b_skid_mpc --agent g1b
# 2. skidpad MPC + EPS, 3회
pixi run python apps/laplab/drive.py --env ros --event skidpad:acl_proving_ground-all:ksae --episodes 3 --cand "name=mpc_eps,driver=mpc.driver:make,params=bridge/recordings/mpc/g1b/skid_mpc.json,transitions=clothoid,act_profile=docs/profiles/fs_eps_example.json" --record g1b_skid_mpc_eps --agent g1b
# 3. skidpad trim C + EPS, 2회 (같은 액추에이터에서의 기준)
pixi run python apps/laplab/drive.py --env ros --event skidpad:acl_proving_ground-all:ksae --episodes 2 --cand "name=C_eps,driver=trim,params=bridge/recordings/mpc/g1b/skid_C.json,transitions=clothoid,act_profile=docs/profiles/fs_eps_example.json" --record g1b_skid_trim_eps --agent g1b
# 4. endurance MPC (a14), 액추에이터 없음, 2회 (G1 31.76-31.77 s, 콘 0)
pixi run python apps/laplab/drive.py --env ros --event circuit:acl_proving_ground-all --episodes 2 --cand "name=mpc,driver=mpc.driver:make,fc=on,params=bridge/recordings/mpc/g1b/endu_mpc.json" --record g1b_endu_mpc --agent g1b
# 5. endurance MPC (a14) + EPS, 3회
pixi run python apps/laplab/drive.py --env ros --event circuit:acl_proving_ground-all --episodes 3 --cand "name=mpc_eps,driver=mpc.driver:make,fc=on,params=bridge/recordings/mpc/g1b/endu_mpc.json,act_profile=docs/profiles/fs_eps_example.json" --record g1b_endu_mpc_eps --agent g1b
# 6. endurance MPC on t00080 params, 3회 (DynEnv 명목 폴백 0.3 %)
pixi run python apps/laplab/drive.py --env ros --event circuit:acl_proving_ground-all --episodes 3 --cand "name=mpc_t80,driver=mpc.driver:make,fc=on,params=bridge/recordings/mpc/g1b/endu_mpc_t80.json" --record g1b_endu_mpc_t80 --agent g1b
# 7. endurance trim t00080 + EPS, 1회 (기준; DynEnv에서는 a14 trim이 EPS로 12회 중 10회 이탈)
pixi run python apps/laplab/drive.py --env ros --event circuit:acl_proving_ground-all --episodes 1 --cand "name=T_eps,driver=trim,fc=on,params=bridge/recordings/mpc/g1b/endu_trim.json,act_profile=docs/profiles/fs_eps_example.json" --record g1b_endu_trim_eps --agent g1b
```

그 구성을 멈추는 기준(시뮬레이션이라 안전 문제가 아니라 데이터 가치 기준):
- DNF가 한 번 나거나, 한 회차 콘이 3개 이상이거나, 폴백이 5 % 이상이면 그 줄의 남은 회차는 돌리지 않습니다. 이 결과 자체가 기록할 결과입니다.

통과 기준 (강건성):

| 항목 | 기준 |
|---|---|
| 1, 4 (A4, 액추에이터 없음) | G1과 같음: DNF 0, 콘 0, 시간 차 ±0.2 s 이내, 폴백 < 0.5 % |
| 2, 5 (MPC + EPS) | DNF 0, 회차당 콘 ≤ 1, 폴백 < 1 %, 시간이 1·4보다 +10 % 이내 (DynEnv: skidpad +0.7 %, endurance +9 %) |
| 6 (t00080 params) | DNF 0, 폴백 < 1 %, 회차당 콘 ≤ 1 |
| 3, 7 (trim + EPS) | 기준선이라 통과 기준 없음. MPC + EPS와 DNF·콘·변화율 포화 비율을 나란히 적음 |

기록할 것: 결과 줄(시간, 콘, DNF 이유), 에피소드의 `act`(조향 지연 RMS, 변화율 포화 비율), MPC 프레임 로그(`status`, `why`, `slack`, `solve_ms`, `wall_ms`, `alpha_f_pred`, `v_ref`, `vx`), 프레임 로그의 `log__act_cmd_steer`(드라이버 명령)와 `cmd`(액추에이터를 지난 명령). 슬롯 뒤 같은 7개 줄을 DynEnv v2에서 `drive.py --env dyn:bridge/recordings/models/ucm_2016_dyn_v2.json`으로 한 번씩 돌려 게임과 나란히 둡니다.

## 12. A4 후속: hang 복귀, 코스 맞춤 게이트, 잡음 ablation (기록 아님, 강건성)

### 12.1 solver hang 뒤 복귀 (`mpc_rearm_max`, `mpc_rearm_s`)

- 예전에는 한 번의 계산이 `mpc_deadline_s`를 넘기면 그 인스턴스를 버리고 에피소드 끝까지 trim으로 갔습니다. EPS처럼 trim이 버티지 못하는 차에서는 그게 이탈이었습니다(11.5).
- 이제 드라이버를 만들 때 예비 솔버 인스턴스를 작업 스레드에서 미리 올립니다(`MpcSolver(chdir=False)`, 0.05 s, 프로세스 cwd를 바꾸지 않음). hang 다음 프레임에 예비를 끼우고, 새 인스턴스는 그림자로 풀다가 `mpc_rearm_s`(0.5 s) 동안 연속으로 건강하면 다시 운전합니다. 에피소드당 `mpc_rearm_max`(3)번까지이고, 끼운 뒤 다음 예비를 다시 백그라운드에서 올립니다. 0이면 예전 동작입니다.
- 멈춘 인스턴스는 예전처럼 해제하지 않습니다(호출이 그 안에 남아 있을 수 있음).
- 시험 훅 `mpc_hang_at`(s): 그 시각 이후 첫 계산에서 솔버 스레드를 기한보다 오래 멈춰 실제 hang을 만듭니다.

무작위 skidpad 6개 × (명목, 그립 −5 %), t = 8 s에 hang 주입, 후보당 12회 (`bench/a4_hang_skid/`):

| 후보 | DNF | 콘 | hang | 복귀 | 폴백 평균 / 최대 |
|---|---|---|---|---|---|
| MPC + EPS, 복귀 켬 | **0** | 0 | 12 | 12 | 2.3 / 2.4 % |
| MPC + EPS, 복귀 끔 (`mpc_rearm_max` 0) | **12** | 12 | 12 | 0 | 50.0 / 50.8 % |
| MPC, 복귀 켬 | 0 | 0 | 12 | 12 | 2.3 / 2.6 % |
| MPC, 복귀 끔 | 0 | 0 | 12 | 0 | 70.7 / 71.0 % |

- 복귀하면 hang 없는 회차보다 0.2–0.4 % 느립니다(그림자 0.5 s 동안 trim).
- 11.5의 hang 4건은 CPU 경합에서 우연히 난 것이라 그대로 재현할 수 없어 시각을 정해 주입했습니다. 주입은 실제로 솔버 스레드가 기한을 넘기게 하므로 경로는 같습니다.

### 12.2 skidpad 코스 맞춤의 레이아웃 사전 정보 게이트 (`apps/laplab/perception.py`)

- 원인: real high(정적 1 s 관찰, 콘 15–18개)에서 템플릿 탐색이 교차점을 차 앞 3–45 m 전체에서 찾다가 링 하나만큼(11–13 m) 어긋난 자리에 맞췄고, 온라인 재적합은 그 틀린 중심에서 다시 시작해 그대로 남았습니다.
- 사전 정보: 차는 앞끝을 출발선에 맞춰 서고(`layout["stage_m"]` = 차 앞 길이), 규정상 출발선은 교차점 15 m 앞입니다(`layout["start"]`). 레이아웃 지식이지 콘 위치가 아닙니다.
- `fit_skidpad`:
  - 템플릿 탐색은 사전 교차점 ±3 m 안에서만 합니다.
  - 맞춤을 받는 조건: 교차점이 사전 위치에서 앞뒤·옆으로 3 m 안, 두 중심을 잇는 선이 출발 방향과 직각에서 12° 안, 각 중심이 사전 위치에서 3 m 안, 링 반지름과 중심 거리가 규정 템플릿에서 1 m 안.
  - 첫 맞춤이 조건을 못 맞추면 사전 위치에서 링 맞춤을 다시 하고, 그것도 안 되면 사전 위치 자체를 씁니다(`diag["gate"]` = fit / prior_fit / prior).
  - 온라인 재적합이 조건을 못 맞추면 `ValueError`를 내고, `OnlineRefit`은 이전 코스를 유지합니다.
- 정적 첫 맞춤만 다시 계산(레이아웃 7개 × 조건 7개 × 시드 3개 = 147건): 중심 오차 최대 13 m → **1.6 m**.
- 주행(`bench/a4_gate_skid/`, real high, 레이아웃 6개): 지도 실패 DNF trim C 4 → **0**, MPC 4 → **0**. trim C real high DNF 4/6 → 0/6 (콘 27개는 남음: high 잡음의 코스 오차).
- P1 참고(docs/17): bench의 perc mid/high는 실제 LiDAR 파이프라인보다 5–8배 비관적입니다. 게이트는 그 최악 조건에서 지도가 링 하나만큼 틀리는 일을 막는 것이고, 실제 검출기에서는 거의 걸리지 않을 것입니다.

### 12.3 위치·인지 잡음에서의 슬랙 폴백: ablation

11.5에서 MPC + EPS 구성은 real mid의 슬랙 폴백이 0.1 % 이하였고, 액추에이터 없는 MPC는 최대 17 %였습니다. 무엇이 효과를 냈는지 나눴습니다. 무작위 skidpad 6개 × 2개 조건, 후보당 12회이고, 12.2 게이트를 적용한 상태입니다.

| 후보 | 'real' (bench mid/high 인지): mid DNF, 콘, 슬랙 폴백 중앙값 / 최대 | high | P1 표 ×2: real mid | real high |
|---|---|---|---|---|
| 기준 (액추에이터 없음) | 0/6, 8, 2.4 / 13.8 % | 3/6, 55, 31 / 52 % | 0/6, 1, 0.2 / 0.3 % | 3/6, 60, 32 / 56 % |
| + `est_delay` 2 | 0/6, 0, 0.4 / 5.3 % | 3/6, 99, 43 / 49 % | 0/6, 1, 0.2 / 2.1 % | 1/6, 70, 31 / 47 % |
| + 지연 상태 (`mpc_steer_tau` 0.064) | 0/6, 0, 0.4 / 2.1 % | 1/6, 87, 28 / 43 % | 0/6, 2, 0.2 / 0.4 % | 1/6, 53, 23 / 46 % |
| + 둘 다 | 0/6, 2, 0.2 / 6.4 % | 0/6, 69, 16 / 31 % | 0/6, 1, 0.0 / 0.3 % | 0/6, 65, 28 / 43 % |
| EPS 전체 (액추에이터 + MPC가 앎) | 0/6, 1, 0.0 / 0.0 % | 5/6, 49, 7 / 17 % | | |
| EPS, `est_delay` 0 | 0/6, 5, 0.0 / 0.5 % | 5/6, 37, 10 / 16 % | | |
| EPS, 지연 상태 끔 | 1/6, 31, 1.7 / 4.4 % | 6/6, 83, 10 / 16 % | | |
| EPS, 변화율 상한 끔 | 0/6, 0, 0.0 / 0.1 % | 5/6, 42, 6 / 14 % | | |
| trim C | | | 0/6, 5, 0 | 0/6, 9, 0 |

- bench 'real mid'의 슬랙 폴백은 대부분 비관적인 인지 프리셋(코스 오차) 탓이었습니다. P1의 보정 표 모델(×2)에서는 같은 위치 잡음에서도 기준 MPC의 폴백이 0.2–0.3 %, 콘 1개입니다.
- 지연 상태는 액추에이터가 없어도 잡음 필터처럼 작동합니다. 'real mid'에서는 최대 폴백을 13.8 %에서 2.1 %로 낮추고, real high에서는 DNF를 3에서 1로 줄입니다. EPS 구성에서도 지연 상태가 가장 큰 몫이었습니다(끄면 real mid 콘 31개). `est_delay`와 변화율 상한은 영향이 작습니다.
- **위치 잡음 high(위치 RMS 1.1 m)는 남은 약점입니다.** 액추에이터 없는 어느 조합도 슬랙 폴백 중앙값을 15 % 아래로 내리지 못하고, trim C(DNF 0)보다 나쁩니다. 이 조건에서는 hang도 많았습니다(기준 6회에 14번). 잡음 낀 초기 상태에서 QP가 오래 걸리는 것으로 보입니다. 다음 일은 상태 필터나 제약 여유(코리도·슬립 슬랙을 잡음 크기만큼), 그리고 acados QP 반복 상한입니다.
- **기본값은 바꾸지 않았습니다.** 지연 상태의 명목 비용을 봤습니다:
  - ACL skidpad·accel: 같음 (19.65 대 19.65 s, 7.164 대 7.164 s).
  - ACL endurance, 4개 조건: 콘 3개에서 0개, 0.4 % 빠름.
  - 무작위 endurance 8개 × 4개 조건: 0.9 % 빠르지만 콘이 4개에서 8개로 늘었습니다(레이아웃 106의 그립 감소 조건에 몰림).
  - 명목 비용이 0이 아니고, 잡음 이득은 실제 검출기 수준(P1 표)에서는 작습니다. 그래서 `mpc_steer_tau`는 −1(자동: 액추에이터 프로파일이나 모델 컴플라이언스)로 둡니다. 위치 추정이 나쁜 차라면 0.06 s 정도를 params로 켜는 것을 권합니다.
- 실행 중 CPU 경합으로 hang이 34회 났지만 12.1의 복귀로 모두 회복했습니다. 결과는 `bench/a4_abl_skid/`, `a4_tbl_skid/`, `a4_lag_endu/`, `a4_lag_nom/`에 있습니다.
- randeval 조건 `real mid table2`, `real high table2`: 위치 잡음 mid/high + P1 표 검출기 ×2 + online 재적합 + 바퀴 신호 없음. 표 파일은 `data/recordings/perception/eval/table_hoop_real/perc_table.json`(git 제외)입니다.

### 12.4 G1b 결과 (2026-12-03 22:00–22:10, 게임, 11.6 프로토콜 그대로, 튜닝 없음)

ACL Proving Ground `all`, Practice, 회차마다 같은 params. A4 MPC(지연 상태, 속도 상한 두 가지, hang 복귀)입니다. 기록은 `bridge/recordings/frames/g1b_*`에 있습니다.

| 줄 | 구성 | 회차별 시간 (s) | 콘 | MPC 폴백 | 조향 지연 RMS / 변화율 포화 | 기준 | 판정 |
|---|---|---|---|---|---|---|---|
| 1 | skidpad MPC | 19.12, 19.12, 19.11 | 0 | 0.3, 0, 0 % | | G1 19.17–19.18, 콘 0 | 통과 |
| 2 | skidpad MPC + EPS | 19.27, 19.26, 19.25 | 0 | 0 | 0.031 / 1.5–1.8 % | 1보다 +10 % 이내 (+0.8 %) | 통과 |
| 3 | skidpad trim C + EPS | 21.92, 21.79 (+2.6, +2.5 s 벌점) | 21, 20 | | 0.075 / 22 % | 기준선 | |
| 4 | endurance MPC (a14) | 31.78, 31.77 | 0 | 0 | | G1 31.76–31.77, 콘 0 | 통과 |
| 5 | endurance MPC + EPS | 34.75, 34.78, 34.74 | 0 | 0–0.04 % | 0.048 / 5.8–6.3 % | 4보다 +10 % 이내 (+9.4 %) | 통과 |
| 6 | endurance MPC, t00080 params | 30.52, 30.55, 30.54 (콘 벌점 2 s 포함) | 1, 1, 1 | 0.05, 0.38, 0.05 % | | DNF 0, 폴백 < 1 %, 콘 ≤ 1 | 통과 |
| 7 | endurance trim t00080 + EPS | DNF (149 m에서 이탈) | | | 0.25 / 36 % | 기준선 | |

- 액추에이터가 없을 때 A4는 G1과 같습니다(skidpad는 0.06 s 빠름, 콘 0). 게임 조향은 지연 상태 문턱(0.025 s) 아래라 지연 상태와 변화율 상한은 꺼져 있고, 바뀐 것은 도달 가능 속도 상한뿐입니다.
- EPS 예시 프로파일에서는 MPC가 두 이벤트 모두 콘 0으로 완주하고, 같은 액추에이터의 trim은 skidpad에서 회차당 콘 20개, endurance에서 이탈합니다. 시간 손실(skidpad +0.8 %, endurance +9.4 %)은 DynEnv 예측(+0.7 %, +9 %, 11.3)과 맞습니다. 변화율 포화 비율은 MPC가 trim의 1/4–1/14입니다.
- t00080 params의 MPC 폴백은 0.05–0.38 %로, DynEnv 예측(0.3 %, A3에서는 3.3 %)과 같은 수준입니다. 매 회차 같은 콘 1개를 칩니다.
- hang은 0회였습니다(MPC 계산 p99 2–5 ms).

### 12.5 기한, 되살리기, arm 전 준비 (F1, 2026-12-04, 실차 경로)

실차 경로(`realcar_bringup --mock`)에서 MPC가 한 번도 넘겨받지 못하던 문제와 게임 `gnss` Accel의 `disarmed:TIMEOUT` 두 번을 보고 고친 것입니다. 실차 쪽 결과는 docs/16 §2.2에 있습니다.

원인:
- **운동학 mock에서 넘겨받지 못함**: mock_ac(운동학, 미끄럼 없음)에서는 넘겨받는 순간(0.6 s, 4 m/s) 앞 마찰 타원 제약의 slack이 22.9이고 천천히 줄었습니다. 그래서 slack 폴백이 이어지다가 status 4 QP에 NaN이 섞였고, 다음 호출이 HPIPM 안에서 돌아오지 않아(기한 초과) 인스턴스가 버려지고 끝까지 trim이었습니다. ROS도 부하도 없는 오프라인 재생에서 같고, I1의 커밋(87b6d45)에서도 숫자가 같습니다. I1·S2·시험의 mock 기록은 모두 폴백 100 %였습니다. 즉 L1·S2·B1의 병합이 나빠지게 한 것이 아니라 처음부터 그랬습니다. 문서의 "98 %"는 DynEnv(사양 모델)에서만 재현됩니다(오프라인 0.984). 워밍업은 적용되어 있었습니다.
- **`gnss` Accel의 TIMEOUT(B1, 14.4)**: 주행 전이 아니라 주행 중(4.2 s, 4.7 s, 11–12 m/s)이었습니다. 직전 프레임의 벽시계 시간이 40–115 ms였고 acados 시간은 1.3 ms였습니다(CPU 약 93 %, 굶음). 첫 회는 한 풀이가 기한 60 ms에 걸렸고 다음 프레임(예비로 바꾸며 다음 예비를 백그라운드에서 올림)이 478 ms 걸려 lease가 끊겼습니다. 둘째 회는 127 ms·110 ms 프레임과 0.2 s 시뮬 공백이었습니다. 게임에서 drive는 보통 우선순위였고, 실차 경로의 `drive.py`는 스스로 보통 아래로 낮추고 있었습니다(버그).
  - 오프라인 측정: 예비 로드 24–47 ms, `set_model` 7–37 ms. 작업 스레드가 바쁘면(로드 중) 제어 프레임 벽시계 p50이 9 → 40 ms로 늘었습니다(GIL 다툼, switch interval로 줄지 않음).
- **기한이 lease보다 김**: 기본 `mpc_deadline_s` 0.25 s > lease 0.2 s. 풀이 하나가 멈추면 trim이 넘겨받기 전에 차가 해제됩니다.

고친 것:
- 기한 기본 0.1 s = lease의 절반(`contract.COMMAND_LEASE_S` 0.2, `SOLVE_DEADLINE_MAX_S`). 기한을 넘겨도 그 프레임의 나머지와 trim 명령, 전송이 lease 안에 듭니다. `drive.py --env ros`는 이보다 큰 후보를 거부합니다(종료 코드 2).
- **arm 전 준비(`MpcDriver.prepare`)**: `drive.py`가 준비를 알리기 전에(해제 상태) 죽은 인스턴스를 되살리거나 예비로 바꾸고, 쓸 인스턴스와 예비 모두를 워밍업합니다(약 20–110 ms). arm 뒤의 `reset()`과 재무장은 아무것도 불러오지 않고 미리 올린 예비만 씁니다. lease 안에서 로드하는 일이 없습니다.
- **되살리기(`MpcSolver.revive`, `mpc_revive_max` 3)**: 기한을 넘긴 호출이 나중에 돌아왔고 결과가 유한하면(바쁜 기계, HPIPM이 멈춘 것이 아님) 솔버 메모리를 리셋해 같은 인스턴스를 다시 씁니다. 되살리든 예비로 바꾸든 새 인스턴스는 그림자로 풀고, trim이 모는 동안 `mpc_rearm_s`(0.5 s) 연속으로 기한 안·slack 낮음이어야 다시 몹니다. 한 번의 기한 초과가 MPC를 끝까지 빼지 않습니다.
- **NaN QP 은퇴**: status 4 실패의 QP 통계에 NaN이 있으면 그 인스턴스를 바로 은퇴시킵니다. 운동학 플랜트에서는 그다음 호출이 영영 돌아오지 않았습니다. 이제 다음 프레임에 워밍업된 예비가 넘겨받습니다.
- 우선순위: ROS 경로의 `drive.py`는 보통 이상(`lowprio.above_normal`), 배치 작업은 그대로 보통 아래.
- 기록: 에피소드마다 명령 간격(`cmd_gaps`: 최대, p99, lease 절반 초과 수)과 MPC 요약(hang, 되살림, 재무장, 늦게 돌아온 시간, 준비).

오프라인 결과(같은 스키드패드, ROS 없음): 운동학 플랜트 폴백 7.4 %(hang 0, 재무장 1: NaN 인스턴스 은퇴 뒤 예비가 넘겨받음; 전에는 100 %), DynEnv 1.6 %. 시험 `tests/python/test_mpc.py`: `test_transient_hang_revives_without_spare`(예비 없이 기한을 넘긴 호출이 돌아오면 되살려 0.5 s 그림자 뒤 MPC가 다시 몲, 그사이 trim), `test_hang_rearm_with_real_spare`(돌아오지 않는 경우 예비).

## 13. A4: 모르는 그립에서 시작하기 (조심스럽게 시작, 한계를 느끼고, 밀어붙이기)

실차 첫날의 문제입니다. V1에서 사양만으로 만든 모델은 횡 그립을 30–40 % 높게 봤습니다. 사람 운전자는 조심스럽게 시작해서 한계를 느끼고, 그다음에 밀어붙입니다. 이 절은 그것을 MPC가 하게 만들고 DynEnv에서 오프라인으로 비교합니다. 기록 경쟁이 아니라 사전 정보가 틀렸을 때의 강건성이 목표입니다.

### 13.1 규정 확인 (docs/formula, 2026 자율주행 포뮬러 규정 v6, 읽기 전용)

- 스키드패드(제40조): 기록은 출발선 통과부터 결승선 통과까지입니다. ~~측정하지 않는 첫 바퀴는 없습니다~~ **정정(2026-12-04, 사용자): 대회 기록은 각 원의 두 번째 바퀴(오른쪽 2바퀴째 + 왼쪽 2바퀴째)의 합입니다. 각 원의 첫 바퀴는 계측하지 않습니다**(13.12, docs/03 4장). 이 절의 아래 비교(4바퀴 전체)는 지금의 `laps4` 채점입니다. 팀당 4회, 가장 낮은 교정 기록이 점수이고, 콘(DOO) 하나에 0.125 s, 코스 이탈과 회전 수 미준수는 DNF입니다. 레이아웃은 2026 KSAE Formula 규정을 따르는데, 그 문서는 docs/formula에 없습니다.
- 가속(제39조): 팀당 4회, 가장 낮은 교정 기록이 점수입니다. 차 앞끝은 출발선 0.3 m 뒤에 섭니다. 콘 하나에 2 s, 코스 이탈은 DNF입니다.
- (정정 전의 읽기) 따라서 공짜 "느끼는 바퀴"는 없습니다. 대신 **4회 중 최고 기록만 세므로 첫 회차를 탐색에 쓰고 다음 회차에 배운 것을 가져가는 것**이 규정이 허용하는 방법입니다. 아래 비교는 모두 이 4회 프로토콜입니다. FS 규정의 비계측 첫 바퀴라면 같은 탐색(13.2의 probe)을 첫 바퀴 안에 넣으면 됩니다.

### 13.2 불확실성을 아는 그립 추정 (`mpc_grip_bayes`, `apps/laplab/mpc/driver.py`)

- 한 개의 마찰 배율 μ(양 축 공통)에 대한 사후분포 N(μ̂, σ²)입니다. 사전값 `mpc_grip0`(1.0), `mpc_grip_sigma0`(0.2), 시간당 확산 `mpc_grip_q`(0.01/√s).
- σ는 정보가 있는 운동에서만 줄어듭니다.
  - 한계 근처(현재 그립에서의 모델 이용률 > 0.7): 측정 횡가속도(모델 + 관측기의 횡 외란) / 모델 값으로 μ를 측정하는 Kalman 갱신입니다. 잡음은 `mpc_grip_r`(0.3) / 가중치입니다.
  - 한계 아래(양 축 슬립각 < 피크의 85 %): 미끄러지지 않고 낸 횡가속도는 μ의 **하한**입니다(×0.95 여유). 하한이 새로 올라갈 때마다 절단 정규분포 갱신(`grip_at_least`)을 합니다.
- MPC가 쓰는 값(마찰 파라미터와 속도 목표의 √ 배율, `mpc_grip_vref_max` 1.6까지)은 μ_eff = max(μ̂ − kσ, 이미 도달한 하한)이고, k = `mpc_grip_k`(1.5)입니다. 확신이 없으면 보수적이고, 증거가 쌓이면 μ̂로 수렴합니다.
- 탐색(`mpc_grip_probe` > 0, 첫 회차에만): σ가 `mpc_grip_sigma_done`(0.04)보다 크면 `mpc_grip_probe_s`(8 s)에 걸쳐 μ_eff에서 μ̂ + probe·σ까지 올립니다. 일부러 한계를 건드려 타이어가 한계를 보여 주게 합니다.
- 회차 간 이어받기(`mpc_grip_carry` 1): reset이 사후분포를 지우지 않습니다. 하네스가 같은 드라이버 객체로 4회를 달리면 다음 회차가 배운 그립으로 시작합니다.
- 저장소(`mpc_grip_store`): drive.py는 회차마다 드라이버를 새로 만들고, 실차는 전원을 끄고 다른 날 다시 옵니다. 그래서 사후분포를 파일에 둡니다.
  - bench params는 숫자만 받으므로 `mpc_grip_store` 1이면 `LAPLAB_GRIP_STORE`(없으면 `data/grip/grip_store.json`, git 제외)를 씁니다. 경로를 문자열로 줘도 됩니다.
  - 결승선을 지나 정지 모드로 바뀔 때 씁니다. 못 지나면 summary()에서 씁니다. 회차당 한 번입니다.
  - 드라이버를 만들 때 읽습니다.
  - 키는 `차 | 트랙 id | 세션`입니다. 차는 `LAPLAB_CAR` 또는 `mpc_grip_car`, 세션은 `mpc_grip_session`(숫자 또는 문자열)입니다.
  - 망각:
    - 적힌 뒤 지난 시간만큼 분산이 커집니다(`mpc_grip_forget_h` 0.01/√h, 하루면 σ +0.05).
    - 같은 차·트랙의 다른 세션 값을 쓸 때는 σ 0.1을 더합니다(`mpc_grip_forget_session`).
    - 분산은 사전 분산(σ0²)을 넘지 않습니다.
    - 미끄러지지 않고 낸 하한은 그 회차의 사실이라 저장하지 않습니다.
  - 그래서 오래된 사후분포는 갓 배운 것만큼 믿지 않습니다.
- 기본값은 꺼짐(`mpc_grip_bayes` 0)이고, 켜지 않으면 A2 동작과 같습니다. `mpc.driver.make`에 `model=` 인자가 생겼습니다(bench 후보 `model=`, 오라클용).

### 13.3 발견: 저그립 출발에서 바퀴가 헛돕니다 (`mpc_tc_slip`)

- 처음 돌린 연구에서 그립 ×0.71이면 **참 그립을 아는 오라클도** 모든 레이아웃에서 첫 원 진입(26 m)에서 이탈했습니다. 속도 목표를 0.8배로 낮춰도 같았습니다.
- 원인: 이 차(DynEnv ucm_2016)는 네 바퀴를 굴립니다. MPC의 출발 단계(4 m/s까지 trim, 스로틀 1)에서 낮은 그립이면 바퀴가 미끄럼비 ~19까지 헛돌고, 게임처럼 이완된 미끄럼 신호와 함께 3 s 넘게 이어집니다. 그동안 앞바퀴의 횡력이 거의 없어서 조향 −0.43에 앞 슬립각 −9°, 요레이트 0.05 rad/s로 밀려 나갑니다. MPC 계획은 앞 슬립 제약 슬랙(5 이상)으로 폴백합니다. ×0.85에서도 출발 미끄럼비가 2.7이었습니다.
- 대책: MPC 드라이버의 실행 스로틀에 트랙션 컨트롤을 넣었습니다(`mpc_tc_slip`, `mpc_tc_gain` 5, accel.LaunchDriver와 같은 규칙: 즉시 자르고 ~0.1 s에 걸쳐 돌려줌). 기본값은 꺼짐(0)입니다. 기존 기준선과 다른 에이전트가 쓰는 MPC 교사 동작을 바꾸지 않으려는 것입니다. 연구의 모든 후보와 오라클은 0.3을 씁니다.
- 레이아웃 201, 오라클: ×1.0 19.845 → 19.859 s(+0.07 %), ×0.85 21.48 → 21.46 s, ×0.71 DNF → 23.47 s.
- 제안: 기본값으로 켜기(0.3). 실차 첫날의 저그립 출발에서도 같은 일이 생깁니다.

### 13.4 스키드패드 결과 (`apps/laplab/mpc/gripstudy.py`, `bench/a4_grip_skid/`)

- 플랜트: v3 × {0.71, 0.83, 1.0, 1.2, 1.4}와 v3c × {0.70, 1.0, 1.25}입니다. v3c의 정상 횡한계는 v3의 1.138배라서 참 그립은 사전 모델(v3) 대비 0.71–1.42입니다. 사전 오차(사전/참 − 1)는 +41 %(낙관)부터 −30 %(비관)까지입니다.
- 레이아웃: 무작위 skidpad 4개(s201–s204), KSAE 채점, 4회. 특권 상태, 추정기 `est=st`(사전 모델을 앎).
- 후보:
  - fixed: 그립 1 고정, 속도 목표는 올릴 수 있음.
  - a2: A2 온라인 추정, 속도 목표는 올리지 않음.
  - a2_up: a2에 속도 목표 올리기를 허용.
  - bayes: 13.2의 사후분포 추정.
  - bayes_probe: bayes에 첫 회차 탐색을 더함.
  - 오라클: 플랜트의 바탕 모델에 맞춘 MPC가 참 배율로 계획합니다.
- 잡음이 없으면 사후분포를 이어받지 않는 후보는 4회가 같으므로 한 번만 돌렸습니다. 모두 192개 수열이고 2918 s 걸렸습니다.

| 후보 | 사전 | 수열 | 최고 기록 격차 평균 / 최대 | 1회차 격차 평균 / 최대 | 회차당 콘 | DNF | 수렴(1 % 이내 유지) | 끝 μ̂ 오차 | 확신까지 (1회차, s) |
|---|---|---|---|---|---|---|---|---|---|
| fixed | 낙관 | 12 | +3.4 / +13.5 % | +3.4 / +13.5 % | **4.50** | 0/48 | 4/12 | | |
| fixed | 비관 | 16 | +6.8 / +10.7 % | +6.8 / +10.7 % | 0 | 0/64 | 4/16 | | |
| a2 | 낙관 | 12 | −0.8 / +2.6 % | −0.8 / +2.6 % | 0.67 | 0/48 | 9/12 | | |
| a2 | 비관 | 16 | +6.7 / +11.1 % | +6.7 / +11.1 % | 0 | 0/64 | 4/16 | | |
| a2_up | 낙관 | 12 | −0.3 / +3.9 % | −0.3 / +3.9 % | 0.92 | 0/48 | 7/12 | | |
| a2_up | 비관 | 16 | +2.7 / +6.2 % | +2.7 / +6.2 % | 0 | 0/64 | 4/16 | | |
| bayes | 낙관 | 12 | −1.6 / +0.1 % | −1.4 / +0.4 % | 0.23 | 0/48 | 11/12 (1회) | +4.6 % | 3.4 |
| bayes | 정확 | 4 | +0.3 / +0.3 % | +1.4 / +1.4 % | 0 | 0/16 | 4/4 (2회) | +0.1 % | 4.2 |
| bayes | 비관 | 16 | **−0.1 / +1.0 %** | +4.5 / +8.0 % | 0 | 0/64 | **16/16 (2회)** | −5.7 % | 6.6 |
| bayes_probe | 낙관 | 12 | −1.7 / −0.0 % | −1.5 / +0.2 % | 0.27 | 1/48 | 9/12 (1회) | +4.6 % | 2.9 |
| bayes_probe | 정확 | 4 | +0.4 / +0.4 % | +0.7 / +0.7 % | 0 | 0/16 | 4/4 (1회) | +0.2 % | 3.2 |
| bayes_probe | 비관 | 16 | +0.0 / +1.3 % | **+2.4 / +5.0 %** | 0 | 0/64 | 12/16 (2회) | −5.7 % | 3.8 |

참 그립별 격차입니다(최고 / 1회차, %, 레이아웃 4개 평균).

| 참 | 사전 오차 | fixed | a2 | a2_up | bayes | bayes_probe |
|---|---|---|---|---|---|---|
| v3 ×0.71 | +41 % | +11.0 / +11.0 | +1.4 / +1.4 | +2.7 / +2.7 | −0.6 / −0.6 | −0.6 / −0.4 (DNF 1/16) |
| v3c ×0.70 | +26 % | −2.8 / −2.8 | −4.3 / −4.3 | −4.3 / −4.3 | −4.3 / −4.1 | −4.3 / −4.3 |
| v3 ×0.83 | +20 % | +2.1 / +2.1 | +0.4 / +0.4 | +0.7 / +0.7 | +0.1 / +0.4 | −0.1 / +0.1 |
| v3 ×1.00 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | +0.3 / +1.4 | +0.4 / +0.7 |
| v3c ×1.00 | −12 % | +0.7 / +0.7 | +0.2 / +0.2 | −2.4 / −2.4 | −2.3 / −0.3 | −2.2 / −1.4 |
| v3 ×1.20 | −17 % | +5.3 / +5.3 | +4.8 / +4.8 | +1.1 / +1.1 | +0.9 / +3.3 | +0.9 / +1.8 |
| v3 ×1.40 | −29 % | +10.7 / +10.7 | +11.1 / +11.1 | +6.2 / +6.2 | +0.8 / +7.9 | +1.3 / +4.8 |
| v3c ×1.25 | −30 % | +10.4 / +10.4 | +10.7 / +10.7 | +5.8 / +5.8 | +0.2 / +7.3 | +0.2 / +4.6 |

- **낙관 사전(실차 첫날 상황):** 고정 사전은 회차당 콘 4.5개를 치고, ×0.71에서 +11 % 느립니다. A2는 콘 0.67개입니다. bayes는 μ − 1.5σ로 시작하므로 콘 0.23개(1회차 0개)이고, 1회차부터 오라클과 같은 시간입니다.
- **비관 사전:** 고정과 A2는 그립을 쓰지 못해 +7–11 % 느립니다(A2는 속도 목표를 올리지 않고, `GRIP_MAX` 1.15에서 멈춤). bayes는 1회차에 +4.5 %로 배우고 2회차부터 1 % 이내에 머뭅니다(16/16). 탐색을 더하면 1회차 격차가 +4.5 → +2.4 %로 줄어듭니다.
- **정확한 사전:** bayes는 보수적인 시작 때문에 1회차에 +0.7–1.4 % 손해이고, 최고 기록은 +0.3–0.4 %입니다. 이것이 이 방식의 보험료입니다.
- 끝의 μ̂는 낙관 쪽에서 +4.6 %, 비관 쪽에서 −5.7 % 치우칩니다. 참 그립 쪽으로 다 가지 않지만, 최고 기록 격차가 1 % 안이므로 시간에는 거의 영향이 없습니다.
- 사고: bayes_probe는 ×0.71(사전 +41 %) s203의 4회차에 한 번 이탈했습니다(DNF 1/48). 탐색은 1회차에만 하므로 이어받은 사후분포로 공격적으로 달린 회차입니다. hang은 bayes에서 6번 났고 모두 재무장으로 복귀했습니다.
- 주의할 점 두 가지:
  - v3c 행의 오라클은 v3c에 맞춘 MPC입니다. v3c ×0.70에서는 v3 모델 MPC보다 4 % 느리므로, 그 행의 음수 격차는 오라클이 최적이 아니라는 뜻입니다. v3 행이 깨끗한 비교입니다.
  - DynEnv의 `scale_mu`는 마찰 피크를 바꾸고 피크 슬립각은 그대로 둡니다. 그래서 코너링 강성도 μ에 비례하고, 한계 아래 표본도 μ 정보를 담습니다. 실차 타이어에서는 이 하한 증거가 약할 수 있습니다(강성은 그립보다 덜 변함).

### 13.5 가속: 회차 간 학습 (`apps/laplab/launchlearn.py`, `bench/a4_grip_accel/`)

- 차가 직접 잰 주행 시간(출발 → 결승선, 정지 모드로 바뀌는 시각)으로 다음 회차의 트랙션 컨트롤 목표(`tc_slip`)를 고릅니다. 로그 공간 탐색입니다: 사전값, ÷2, 더 나은 쪽에서 한 번 더, 세 점을 지나는 포물선의 꼭짓점.
- 먼저 측정 가속도 대 미끄럼비로 피크를 찾는 방법을 시도했는데 실패했습니다. TC가 스로틀을 자르는 동안의 가속도는 어떤 목표든 그 자리가 피크처럼 보이게 만들어서, 시작한 곳에 그대로 머물렀습니다. 그래서 시간만 씁니다(피크 추정과 종방향 그립 g 단위는 기록만 함).
- 비교: DynEnv v3, 그립 ×{0.71, 0.85, 1, 1.2, 1.4}, 틀린 사전 `tc_slip` ∈ {0.05, 0.12, 0.28, 0.45}(게임 튜닝값 0.28), launch_thr 0.64 고정. 오라클은 (tc_slip 8개 × launch_thr 4개) 격자 중 최고입니다.
- ×1.2 이상: 바퀴가 견인 한계에 닿지 않아 모든 설정이 같습니다(격차 0).
- ×1.0 이하(12개 조합), 4회 중 최고:
  - 고정 사전: 평균 +2.6 %, 최대 +7.5 %.
  - 학습: 평균 +0.8 %, 최대 +5.0 %. 격자 밖(0.56–0.6)을 찾아 오라클보다 빠른 경우도 있습니다(−2.4 %).
- 지형이 울퉁불퉁합니다(×0.85에서는 0.05가 최고, ×0.71과 ×1.0에서는 0.45가 최고). 이완된 미끄럼 신호와 TC의 상호작용 때문인 것 같고, 이 숫자가 실차로 그대로 옮겨질지는 약하게 믿습니다. 탐색 회차(2–3회차)는 사전보다 최대 +6 % 느릴 수 있지만, 최고 기록만 세므로 점수에는 영향이 없습니다.

### 13.6 QP 위생: 반복 상한과 시간 예산

- 반복 상한은 이미 빌드에 있습니다(`qp_iter_max` 50). 이번에 계측을 추가했습니다.
  - 프레임마다 QP 반복 수를 기록합니다(`qp_iter`; summary의 `qp_iter_p99`, `qp_iter_max`).
  - 기한을 넘겨 버린 호출이 나중에 돌아오는지, 언제 몇 번 반복하고 돌아오는지 기록합니다(`hung_late`).
- real high 잡음, 무작위 skidpad 3개 × 2회(`bench/a4_hyg_high/`): hang 12번, 재무장 9번입니다(회차당 상한 3번이라 4번째 hang은 trim으로 끝남).
  - 버린 호출 12개 중 3개는 돌아왔습니다: 0.009 s/10회, 0.31 s/114회, 0.41 s/111회.
  - 나머지 9개는 에피소드가 끝날 때까지 돌아오지 않았습니다. HPIPM 안에서 멈춘 것이라 반복 상한으로는 막을 수 없습니다.
  - 0.009 s짜리는 QP가 아니라 CPU 경합으로 기한을 놓친 것입니다.
  - 프레임당 QP 반복 p99는 110–170회, 최대 227회입니다(첫 프레임 SQP 5회 × 50회 상한까지 가능). 잡음이 크면 상한에 자주 닿습니다.
- 결론: 시간 예산은 이미 있는 기한(`mpc_deadline_s` 0.25 s)과 재무장이 맡습니다. acados SQP_RTI + HPIPM에는 호출 안의 벽시계 시간 제한이 없습니다. 상한을 50 → 20으로 낮추면 0.3–0.4 s짜리 긴 호출은 줄겠지만, 돌아오지 않는 멈춤은 그대로입니다. 구조 해시가 바뀌어 재빌드가 필요하므로 이번에는 바꾸지 않았습니다.
- real high에서는 폴백이 여전히 41–86 %이고 6회 중 1회 이탈입니다(12.3과 같은 약점). 이 조건은 P1 기준으로 비관적인 잡음입니다.

### 13.7 G 슬롯 결과 (2026-12-04 02:10–02:23, 게임 ACL skidpad, KSAE, relay 40cc6b4)

- 조건:
  - G1b skid_mpc params에 `mpc_grip_bayes` 1, `mpc_tc_slip` 0.3, `mpc_grip_vref_max` 1.6을 더했습니다.
  - 사전 `mpc_grip0`는 1.3(낙관)과 0.8(비관)이고, 각각 4회입니다.
  - 기준: 콘 0, DNF 0, 4회차가 G1의 +1 % 이내.
- 첫 시도(저장소 없음): drive.py가 회차마다 드라이버를 새로 만들어서 사후분포가 이어지지 않았습니다. 네 회차가 모두 1회차였습니다.
- 두 번째 시도(저장소 켬, `mpc_grip_store` 1, 사전마다 다른 저장소 파일):

| 사전 | 회차 1–4 (s) | 콘 | DNF | 4회차 vs G1b 19.11–19.12 | μ̂ ± σ (끝) | 계획 그립 μ_eff | 확신까지 |
|---|---|---|---|---|---|---|---|
| 1.3, 저장소 없음 | 19.532, 19.587, 19.560, 19.559 | 0 | 0 | +2.3 % | 1.058 ± 0.021 | 1.026 | 매 회차 3.8–4.6 s |
| 0.8, 저장소 없음 | 19.907, 19.973, 19.928, 19.939 | 0 | 0 | +4.3 % | 1.070 ± 0.021 | 1.054–1.068 (그 회차의 하한) | 매 회차 7.3–7.5 s |
| 1.3, 저장소 | 19.587, **19.090, 19.071, 19.073** | 0 | 0 | **−0.2 %** | 1.070 ± 0.021 | 1.039 | 1회차 4.5 s, 이후 0 s |
| 0.8, 저장소 | 19.948, **19.071, 19.071, 19.073** | 0 | 0 | **−0.2 %** | 1.070 ± 0.021 | 1.039 | 1회차 7.4 s, 이후 0 s |

- 세 기준 모두 통과했습니다. 2회차부터 사전과 상관없이 19.07–19.09 s로, G1b(19.11–19.12)와 G1(19.17–19.18)보다 빠릅니다.
- 게임 타이어에서도 두 사전이 같은 값(μ̂ 1.07, 기본 MPC 모델 대비)으로 수렴했습니다. 낙관 사전에서도 콘, 이탈, 폴백이 없었습니다(폴백 최대 0.08 %, hang 0, TC 개입 0).
- 여유의 비용(따로 보고): 확신한 뒤 MPC는 μ̂ − 1.5σ = 1.039로 계획합니다. μ̂ = 1.070보다 그립이 2.9 % 낮고, 정상 선회 속도로는 √ 배율로 약 1.5 % 낮습니다. k를 줄이면 이것을 시간으로 바꿀 수 있지만 안전과 속도의 맞바꿈이라 바꾸지 않았습니다. k = 0일 때의 시간은 재지 않았습니다.

### 13.8 `set_path` 비용 (코스 재적합마다 호출)

- P1의 course node(07adf60)에서 남은 비용은 `MpcDriver.set_path`였습니다. 경합이 없을 때 약 290 ms, GIL 경합에서 670–880 ms가 걸렸습니다.
- 대부분은 두 곳이었습니다.
  - 스키드패드 코스 corridor: 점마다 법선 오프셋 301개를 `inside_lanes_vec`로 검사.
  - 속도 프로파일 패스: numpy 스칼라 인덱싱이 들어간 순차 루프. `_build_ref`에서 다섯 번, trim에서 한 번, 램프 창이 있으면 각각 두 배.
- 바꾼 것(`mpc/refs.py`, 동작과 기본값은 그대로):
  - `speed_profile_fast` / `path_profile`: `driver.speed_profile` / `PathDriver._profile`과 같은 연산을 같은 순서로 Python float에서 합니다.
  - `skidpad_corridor_fast`: 차선(두 고리, 진입·진출 캡슐, 교차점 상자)이 각 법선 광선을 자르는 구간을 해석적으로 구합니다. 같은 0.02 m 격자에서 처음 밖으로 나가는 점을 찾고, 그 앞뒤 격자점을 `inside_lanes_vec`로 확인합니다. 경계가 격자점에 정확히 걸리면 주변 6점을 보고, 그래도 안 맞는 광선만 원래 방식으로 전부 훑습니다.
  - 가속도 고정점 반복은 이미 고정점이면 멈춥니다(같은 프로파일이 다시 나오므로 결과가 같음).
- 같은 프로세스에서 이전·이후를 번갈아 12번씩 재었고(G1b params, ACL), 다른 에이전트와 CPU를 함께 썼습니다:

| 이벤트 | 이전 min / 중앙 | 이후 min / 중앙 | 출력 차이 |
|---|---|---|---|
| skidpad (clothoid, 1092점) | 221 / 257 ms | **21 / 23 ms** | 0 |
| endurance (fc on, 479점) | 20 / 20 ms | **7.6 / 8.4 ms** | 0 |

- `tests/python/test_mpc_refs_fast.py`: 합성 skidpad(clothoid, tangent, trim 경로, 램프 창 ×0.8 / ×0.9), accel, oval(마찰원 켬/끔)과 배열 a_lat / v_max에서 결과가 같은지 봅니다. 프로파일은 1e-12 이내, corridor는 비트 단위로 같고, 경로를 옆으로 옮긴 광선과 `PathRef.build` 전체도 비교합니다. 실제로는 모두 차이 0입니다.
- 작은 변화만 다시 계산하는 증분 갱신은 만들지 않았습니다. 이미 목표(< 30 ms) 안입니다.

### 13.9 다음

- `mpc_tc_slip` 기본값은 B2의 DAgger가 끝난 뒤 정합니다(지금은 0).
- 실행 명령을 되먹이는 경로와 cold start는 13.10에서 다룹니다.
- 랩마다 배우는 MPC(LMPC, safe set)는 계획만 합니다. 사후분포 이어받기가 그 첫 단계이고, 다음은 이전 랩의 궤적을 종단 집합으로 쓰는 것입니다.

### 13.10 명령 잡음과 EPS: 실행 명령 되먹임, cold start

- 발견(B2, 077e664): 예시 EPS(`docs/profiles/fs_eps_example.json`)를 단 MPC 교사에 DART 잡음을 넣으면 가속 직선에서도 4회 모두 코스를 벗어났습니다.
  - 잡음은 정규화 조향 명령 단위입니다. AR(1), rho 0.95, std 0.02이고 바퀴각으로 약 0.0075 rad(0.43°)입니다.
- 원인: 잡음이 섞인 실행 명령을 `commit_executed`로 MPC에 돌려주면 OCP의 조향 상태 `delta`가 그 값에서 시작하고, 다음 명령은 거기서 이어집니다.
  - 그래서 실행 명령이 프레임마다 잡음 값 n_k만큼 걷는 random walk가 됩니다. 잡음의 변화분이 아니라 값 자체가 쌓입니다.
  - 0.02에서 걸음 하나가 약 0.0075 rad이므로 60 Hz에서 약 0.45 rad/s입니다. EPS의 바퀴각 속도 한계 0.34–0.57 rad/s와 거의 같아서, MPC는 잡음을 되돌리는 데 속도 한계를 다 씁니다(포화).
  - EPS가 없을 때는 OCP의 속도 상한이 넉넉해서 흔들리기만 하고 완주했습니다.
- 실제 차에 해당하는 경우는 다릅니다. 실제 차에서는 MPC가 자기가 보낸 명령을 정확히 알고, 잡음은 바퀴(EPS 추종 오차)에 있습니다.
  - 그 형태(자기 명령 유지, 실행 명령은 되먹이지 않음)로 돌리면 같은 잡음에서도 4회 모두 완주했습니다.
  - C2의 게임 확인(05:43–05:50)에서 DNF가 없었던 것도 같은 이유입니다. 게임의 주 드라이버에는 `commit_executed`가 오지 않습니다(drive.py는 shadow에만 부르고 `ActuatedDriver`도 되먹이지 않습니다).
- 고친 것: `mpc_exec_band`(rad, 기본 **0.05**, 0이면 이전 동작).
  - OCP의 조향 상태는 이 드라이버의 마지막 자기 명령에서 시작하되, 실행 명령에서 band 이상 벗어나지 않게 자릅니다. 잡음 크기의 차이는 쌓이지 않고, 다른 드라이버가 몬 경우(DAgger의 학생, hand-back)처럼 큰 차이는 band 안까지 따라갑니다.
  - 바퀴각 지연 상태 `delta_a`는 실행 명령을 따릅니다. 실제 바퀴는 잡음 섞인 명령을 따르기 때문입니다.
  - 자기 명령과 실행 명령이 같으면(게임, DynEnv 단독, 잡음 없음) 결과가 비트 단위로 같습니다.
- 강건성 스윕(`data/notes/mpc_a4/eps_noise.py`, 로컬):
  - DynEnv v3, A2 params(`bridge/recordings/mpc/a2/skid_mpc.json`), est=st, 교사는 특권 상태를 봅니다. 예시 EPS는 DR 없이 공칭값입니다.
  - 조건마다 4회(시드 0–3)이고, 회차마다 새 프로세스입니다.
  - "+1f/+2f": MPC가 모르는 플랜트 지연입니다. "rate ×0.7/×1.3": 플랜트 EPS 속도만 바꾸고 MPC에는 공칭값을 알립니다. "meas": `Obs.steer_meas`에 백색 잡음 0.02입니다.
  - 시간은 벌점을 포함한 cost의 완주 평균입니다.

| 이벤트 | 조건 | 이전 (band 0) | **band 0.05** |
|---|---|---|---|
| accel | EPS, 잡음 0 | 0/4 DNF, 5.118 s | 0/4, 5.118 s (같음) |
| accel | EPS, 잡음 0.01 | 0/4, 5.119 s | 0/4, 5.126 s |
| accel | EPS, 잡음 0.02 | **4/4 DNF** | 0/4, 5.145 s |
| accel | EPS, 잡음 0.05 | **4/4 DNF** | 0/4, 5.755 s (콘 1) |
| accel | EPS 없음, 잡음 0.02 / 0.05 | 0/4, 5.126 / 7.651 s (콘 5) | 0/4, 5.121 / 5.125 s |
| accel | EPS, 0.02, +1f / +2f | **4/4 / 4/4 DNF** | 0/4, 5.144 / 5.141 s |
| accel | EPS, 0.02, rate ×0.7 / ×1.3 | **4/4 / 4/4 DNF** | 0/4, 5.145 / 5.145 s |
| accel | EPS, 0.02, meas 0.02 | **4/4 DNF** | 0/4, 5.145 s |
| skidpad | EPS, 잡음 0 | 0/4, 19.753 s | 0/4, 19.753 s (같음) |
| skidpad | EPS, 잡음 0.01 | 0/4, 20.274 s (콘 3) | 0/4, 19.761 s |
| skidpad | EPS, 잡음 0.02 | **4/4 DNF** | 0/4, 19.771 s |
| skidpad | EPS, 잡음 0.05 | **4/4 DNF** | 0/4, 19.871 s |
| skidpad | EPS 없음, 잡음 0.02 / 0.05 | 0/4, 19.912 / 20.833 s (콘 4) | 0/4, 19.682 / 19.840 s |
| skidpad | EPS, 0.02, +1f / +2f | **4/4 / 4/4 DNF** | 0/4, 19.804 / 19.861 s |
| skidpad | EPS, 0.02, rate ×0.7 / ×1.3 | **3/4 / 4/4 DNF** | 0/4, 19.836 / 19.771 s |
| skidpad | EPS, 0.02, meas 0.02 | **4/4 DNF** | 0/4, 19.771 s |

- band 0.05에서는 96회 모두 완주했고 skidpad 콘은 0입니다. 잡음 없을 때보다 늘어난 시간은 0.02에서 skidpad +0.09 %, accel +0.5 %입니다.
- 이전보다 느린 칸은 EPS, 잡음 0.01 accel 하나(+0.007 s)입니다. 이전 동작은 이 칸에서도 조향 속도 p99가 0.97 /s로 두 배였고, skidpad의 같은 잡음에서는 콘 3개를 쳤습니다.
- MPC는 `steer_meas`를 읽지 않습니다. 그래서 측정 잡음은 결과를 바꾸지 않습니다(위 표에서 같은 숫자). 측정 조향을 `delta_a`에 섞는 것은 하지 않았습니다.
- B2의 설정 그대로(DR 플랜트 v3/v3c, 생성 레이아웃, 프로파일 DR 뽑기, 잡음 0.02):

| 묶음 | band 0 | band 0.05 |
|---|---|---|
| 사례 1 (ep1, gen-accel-0) | DNF | 완주 5.175 s |
| smoke 8회 (seed 77) | 6/8 DNF, 콘 22 | 0/8 DNF, 콘 0, 평균 14.575 s (잡음 없음 14.563 s) |

- cold start(C2의 게임 관찰): 새 프로세스의 첫 회차에서 폴백 7.3 %, wall p99 60 ms였고 오른쪽→왼쪽 전환에서 DNF가 났습니다. 두 번째 회차는 폴백 0, p99 12 ms였습니다.
  - `mpc_warmup`(기본 **5**): 드라이버가 아직 풀어 본 적 없는 솔버를 받으면 직선 10 m/s 가짜 상태로 5번 풉니다. watchdog 경로라 솔버 스레드도 이때 시작합니다. 그 뒤 솔버 메모리를 reset합니다.
  - 솔버 인스턴스마다 한 번만 합니다. 주입된 솔버(테스트의 FakeSolver)에는 하지 않습니다.
  - 새 프로세스에서 워밍업 있음과 없음은 잡음 있는 회차까지 출력이 같았습니다(accel 1059.4187 = 1059.4187, `test_warm_up_neutral`은 200프레임 명령이 비트 단위로 같음).
  - 참고: 같은 프로세스에서 이전 회차가 남긴 솔버 메모리(QP warm start)는 잡음 있는 회차의 결과를 조금 바꿉니다(1060.03 / 1061.52 / 1059.42). 이 동작은 그대로 두었습니다.
- 폴백 경로와 EPS(오프라인 주입): 해 하나를 "시간 초과"로 표시해 tail → trim 폴백을 일으키고, 그때 이전 명령이 3프레임 더 돌게 했습니다(게임의 늦은 해).
  - 처음 3 s는 30 %, 그 뒤는 3 %로 주입했습니다. 또는 내내 10 %로 주입했습니다.
  - EPS 있음과 없음, accel과 skidpad, 각 4회에서 모두 DNF 0이었습니다. 폴백은 10–45 %, 시간 손실은 +0.2–1.2 %입니다.
  - 그래서 게임 첫 회차의 DNF는 DynEnv의 폴백 빈도나 지연만으로는 재현되지 않습니다. 남은 후보는 게임 쪽 처음 몇 초의 계산 지연(cold start)이고, 워밍업이 그것을 겨냥합니다. 확인은 게임 슬롯이 필요합니다.

### 13.11 그립 저장소가 회차마다 내려가던 문제 (`mpc_grip_ay`), 이벤트 종류 키

- 관찰(C2): ACL circuit에서 그립 저장소를 켜면 회차마다 느려졌습니다. 게임은 32.06 → 32.89 → 33.41 s였고, DynEnv v3/v3c에서도 같았습니다.
- 재현(`data/notes/mpc_a4/gripratchet.py`, drive.py처럼 회차마다 새 드라이버, 저장소 하나, DynEnv v3, `c2work/gap2/endu_gs.json`):
  - μ̂는 0.922 → 0.894 → 0.869 → 0.855 → 0.844로, cost는 34.25 → 35.67 s로 내려갔습니다.
  - 회차의 측정값 z(가중 평균)가 그 회차의 계획 그립을 따라 내려갔습니다. 계획 그립이 0.853 → 0.780일 때 z는 0.912 → 0.835로, 늘 계획 그립보다 약 0.06 위였습니다. 측정이 계획 그립에 묶여 있었습니다.
- 원인: 측정의 횡가속도가 "계획 그립에서의 모델 + 관측기의 횡 외란"이었습니다.
  - 관측기는 느립니다(`mpc_dist_k` 0.3, 시정수 약 1.4 s). 그래서 과도 구간이 많은 circuit에서는 모델 오차를 다 따라잡지 못하고, z가 실제 그립과 계획 그립 사이에 걸립니다.
  - 계획 그립은 μ̂ − kσ이므로 측정할 때마다 μ̂를 아래로 당깁니다. 그 값이 저장되고 다음 회차는 더 낮게 시작합니다.
  - 관측기 클립(2 m/s²)을 풀어도 결과는 소수 넷째 자리까지 같았습니다. 클립이 아니라 지연 때문입니다.
  - skidpad는 정상 선회라 관측기가 따라잡아서 평평했습니다.
- 고친 것: `mpc_grip_ay`(기본 1, `mpc_grip_bayes`를 켰을 때만 씀; 0이면 이전 방식).
  - 측정 횡가속도를 상태에서 직접 구합니다: vx·r + dvy/dt(vy의 프레임 차분).
  - 모델 값과 똑같이 `mpc_grip_ay_tau` 0.1 s로 저역통과해 위상을 맞춥니다.
  - 같은 프레임이 다시 오면 건너뛰고, 0.1 s 넘게 끊기면 처음부터 시작합니다. 하한(lower bound) 갱신도 이 값을 씁니다.

| 플랜트 (5회 또는 4회) | 이전 μ̂ / cost | `mpc_grip_ay` 1 μ̂ / cost |
|---|---|---|
| circuit v3 | 0.922→0.844 / 34.25→35.67 s | 0.999, 0.997, 0.996, 0.996, 0.996 / 33.06, 32.55, 32.57, 32.57, 32.57 s |
| circuit v3c | 0.955→0.907 / 33.88→34.40 s | 1.097, 1.093, 1.093, 1.094, 1.091 / 31.91, 30.99, 31.01, 30.99, 31.02 s |
| circuit v3g (3회) | 0.944→0.902 / 34.00, 33.96, 34.37 s | 1.066, 1.064, 1.064 / 32.28, 31.44, 31.45 s |
| circuit v3 그립 ×0.8 | - | 0.833, 0.832, 0.832, 0.832 / 35.96 s (4회 모두) |
| skidpad v3 (8회) | 0.995 고정 / 19.919, 이후 19.748 s | 0.997 고정 / 19.892, 이후 19.733–19.736 s |
| skidpad v3 그립 ×0.8 | - | 0.813 고정 / 21.93, 이후 21.91 s |

- skidpad는 8회 동안 평평하고, 이전보다 약 0.013 s 빠릅니다.
- C2의 v3g는 이전 방식에서도 거의 평평했습니다(31.29 / 31.46 / 31.46 s). 하지만 빈 저장소에서 시작한 위 재현에서는 v3g도 내려갔습니다.
  - C2의 묶음에서는 같은 키의 skidpad 회차가 먼저 돌아, circuit이 skidpad의 좁은 사후분포(sd 약 0.02)로 시작했습니다.
  - 내려가는 속도는 계획 그립과 μ̂의 차이(kσ)에 비례합니다. 그래서 플랜트 차이보다 저장소에 먼저 들어 있던 값의 차이로 보입니다.
  - 새 측정에서는 v3, v3c, v3g 모두 평평하므로 "트랙션 한계 탈출을 낮은 횡 μ로 읽는" 별도 처리는 넣지 않았습니다.
- 저장소 키(`_grip_key_parts`): track 자리에 이벤트 종류를 붙입니다(`acl_proving_ground-all:circuit`, `:skidpad`, `:accel`, `course_kind`).
  - ACL 'all' 지도의 skidpad와 circuit은 하중과 노면 사용이 달라서 서로 다른 항목이어야 합니다. C2의 DynEnv 묶음에서는 skidpad가 먼저 쓴 항목을 circuit이 받아 쓰고 있었습니다.
  - 종류가 붙은 항목이 없으면 이전 키(car | track | session)를 읽습니다(`legacy_key`). 쓰기는 늘 새 키입니다.

### 13.12 실차 스택 스키드패드가 느리던 원인, 기록 규칙, 결승 뒤 정지 (G1, 2026-12-04)

사용자 시연(게임 ACL, `realcar_bringup --game acl_proving_ground-all --mission skidpad`, 실차 스택: MPC + st 추정기 + 코스 노드 + 그립 저장소)에서 세 가지가 나왔습니다. 계측 바퀴(오른쪽 2바퀴째 + 왼쪽 2바퀴째)의 합이 15.85 s로 느렸고, 차가 원 가운데(교차점 3 m 뒤)에서 멈췄고, 기록 규칙이 대회와 달랐습니다.

**원인 (느림).** 실차 스택의 MPC는 속도 목표를 `PathRef.build`에서 `min(a_lat 파라미터, 모델 ay 표) × √grip`로 정합니다. 실차 설정(`spec_stack.mpc_params`)에는 `a_lat`이 없어서 경로 추종기의 기본값 8 m/s²가 쓰였습니다. 이 값은 차 모델 정상 선회 한계의 약 52 %라서, 사전 그립 μ_eff = 1 − 1.5 × 0.2 = 0.7의 √를 곱해 v_ref 약 7.1 m/s였습니다.
- 그립 사후분포(13.2)는 활용도(모델 한계 대비 횡가속)가 0.7을 넘을 때만 측정으로 갱신합니다. 활용도 약 0.4로 달렸으므로 한 번도 배우지 못했고(sd 0.20 그대로), 저장소에도 배운 것이 없었습니다.
- 증거(DynEnv, 변경 전 코드, FSK 2026 Skidpad mock, 그립 ×1/×0.85/×0.7): 계측 합(GT 시각) 15.73 / 15.75 / 15.08 s, 모델 한계 시간의 63 / 68 / 79 %, 계측 바퀴 시작에서 sd 0.20 / 0.20 / 0.09. 게임 시연: 15.85 s, 63 %, sd 0.20.

**고친 것.** 튜닝 값이 아니라 구조입니다(k = 1.5 그대로).
- `mpc_a_lat` 0: MPC 속도 목표의 횡가속 한계를 모델 표 자체로 둡니다(`refs.PathRef.build`, 실차 설정의 기본). 이제 목표가 모델 한계 × 계획 그립이라, 첫 바퀴(비계측)에서 활용도가 0.7을 넘고 사후분포가 배웁니다.
- 스키드패드 전환은 `clothoid`(진입·교차에서 곡률이 계단이 아님).
- TC 켬(`mpc_tc_slip` 0.3, 실차는 측정 슬립비 14장). 그립 ×0.7에서 전 스로틀 발진이 슬립비 6–30으로 헛돌았고, 단일 트랙 모델은 결합 슬립이 없어서 이것을 낮은 μ로 읽었습니다(0.3 s에 μ̂ 1.0 → 0.53, 진입 코너 DNF, 저장소에 남음).
- 바퀴가 헛돌거나 잠긴 동안(최대 슬립비 > `mpc_grip_sr_max` 0.25)은 그립 증거로 쓰지 않습니다.
- 관측기의 요 외란이 한계(2 rad/s²)에 붙으면 모델이 차의 요를 설명하지 못하는 것입니다(축 사이 그립 균형이 모델과 다름). 그때는 활용도 증거를 버리고, 지금 낸 횡가속을 한계로 읽습니다(z = 횡가속 / 그립 1의 모델 한계). `spec_stack`의 DR 플랜트 하나(앞 μ +19 %, 뒤 μ −14 %)가 한 사후분포로는 뒤를 과대평가해(μ̂ 0.955) 첫 바퀴에서 스핀했습니다. 고친 뒤 μ̂ 0.87로 수렴하고 기록 10.00 s, 미끄러짐 상태 0. 게임과 DynEnv 회차의 요 외란은 최대 0.82 rad/s²라 이 규칙이 작동하지 않습니다(위 결과에 영향 없음).
- 마찰 타원 밖 탐색(`mpc_grip_probe`)은 쓰지 않았습니다. 첫 비계측 바퀴 안에서 이미 배우므로(아래 t_sure) 사후분포의 여유 안에서 끝납니다.

**기록 규칙(사용자).** 공식 기록은 각 원의 두 번째 바퀴, 오른쪽 2바퀴째 + 왼쪽 2바퀴째의 합 + 콘 0.125 s입니다(13.1 정정, docs/03 4장). 예전 네 바퀴 해석은 `laps4`입니다.

**결승 뒤 정지(사용자 규칙: "차량 앞대가리가 직진부분의 콘을 넘어가지 않게").** 기록은 다섯 번째 통과에서 정해지고, 차는 탈출 직선을 따라가 코가 탈출 차선의 마지막 콘 쌍을 넘지 않게 멈춥니다.
- 정지선: 코스의 콘(실차는 코스 노드 지도)에서 탈출 직선 양쪽 콘 줄(고리에서 시작해 간격 10 m 이하로 이어진 줄)의 끝, 두 줄 중 먼 쪽(`SkidpadGeometry.exit_lane_end`; 지도에 한쪽 끝 콘이 아직 없어도 정지선이 짧아지지 않게). 결승 마커 뒤로 콘이 없으면 결승 마커 + 6 m(가정, 차 길이 약 3 m를 결승 뒤에 세우는 가장 짧은 구역).
- 코 위치는 사양의 앞 오버행(`vehicle.front_m`)입니다.
- 정지 제동: 계측이 끝나면 2.5 m/s² 제동을 시작해야 할 때 정지 단계로 넘깁니다. 정지 단계는 감속 a = min(5 m/s², 0.5 × 계획 그립 가속도(μ_eff × 모델 한계))의 곡선을 따라 정지선 − 여유까지 서고, 가속하지 않습니다(`PathDriver.stop_speed`, trim도 같음).
- 여유 = 계획 그립에서의 제동 거리 불확실성 k·(σ/μ̂)·v₀²/(2a) + 0.3 m(지도의 정지선 위치 + 위치추정 오차). σ, μ̂는 그 회차의 사후분포입니다(MPC가 정지 단계 시작 때 trim에 넘김).
- 탈출 차선 끝 콘은 차가 다가갈 때야 지도에 들어옵니다(코스 노드 1 Hz). 그래서 정지 단계에서도 코스 노드의 새 코스를 적용합니다(`RemoteRefit`, 전에는 정지 단계에서 막음). 정지선은 지도가 자라며 앞뒤로 움직입니다(DynEnv ACL: 261.4 → 258.1 → 261.7 m).
  - 정지선이 멀어지면 3 m/s 아래에서 약한 스로틀(0.15)로 다가갑니다(경로 방향으로 0.3 m/s 넘게 전진 중이고 정지선 − 여유 전일 때만; 스핀이나 코스 이탈 뒤에는 없음). 정지 단계의 속도 PI는 양의 적분을 쌓지 않습니다. 쌓으면 느리게 다가가는 동안 적분이 브레이크를 막아 정지선을 1 m 넘었습니다(×0.7).
  - 경로를 바꿀 때 trim의 투영 힌트도 호 길이로 옮깁니다(`PreparedPath.apply`). 옛 경로의 인덱스를 그대로 쓰면 탐색 창이 몇 m 어긋났습니다.
- 판정(`realcar_bringup` verdict `stopped_in_area`, 결과 `stop_area`): 정지 상태에서 코가 마지막 콘 뒤(`nose_to_last_cone_m` ≥ 0), 뒤끝이 결승 마커 뒤, 차체가 차선 안. 레이아웃을 아는 mock·게임에서는 GT 자세로도 같은 판정(`stop_area_gt`).

**결과 DynEnv** (`realcar_bringup --mock`, 도메인 58, 식별 모델 v3 + 게임 센서 설정, 플랜트 그립 ×1/×0.85/×0.7, FSK는 콘 검출 잡음 seed 1·2, ACL(`acl_proving_ground-skidpad`)은 seed 3, 회차 a = 빈 그립 저장소, b = a가 남긴 저장소)
| 플랜트 그립 | 변경 전 계측 합(GT) | 변경 후 계측 합(GT), 4회 | 모델 한계 시간 대비 | 활용도 최대(계측 바퀴) | R1 시작 → R2 시작의 sd | 콘 | 정지: 코 − 정지선 |
|---|---|---|---|---|---|---|---|
| ×1 | 15.73 s | 10.00–10.03 s | 99 % | 0.99 | 0.18 → 0.022 (a), 0.025 → 0.020 (b) | 0 | 0.85–0.87 m 뒤 |
| ×0.85 | 15.75 s | 10.82–10.92 s | 100 % | 1.00 | 0.18 → 0.021 (a), 0.025 → 0.020 (b) | 0 | 0.85–0.86 m 뒤 |
| ×0.7 | 15.08 s | 11.88–11.93 s | 101 % | 1.02 | 0.17–0.19 → 0.021 (a), 0.025 → 0.020 (b) | 0 | 0.85–0.86 m 뒤 |
| ×1, ACL 배치(탈출 차선 콘 있음, seed 3) | - | 10.13–10.15 s | 99 % | 0.99 | 0.18 → 0.022 (a), 0.025 → 0.020 (b) | 0 | GT 0.59–0.95 m 뒤 (추정 정지선 기준 0.84 m) |
| ×0.7, ACL 배치 | - | 11.93–12.00 s | 101 % | 1.02 | 0.19 → 0.021 (a), 0.025 → 0.020 (b) | 0 | GT 0.07–0.90 m 뒤 (추정 정지선 기준 0.83 m) |

- 그립은 첫 비계측 바퀴 안에서 배웁니다: 빈 저장소에서 확신 시각(t_sure) 3.2–3.9 s, R2 시작에서 계획 그립이 플랜트의 0.98–1.02배. b 회차는 저장소의 사후분포(sd 0.025)로 시작하고 기록은 a와 같습니다(차이 ±0.05 s).
- 활용도: 그 회차 GT 속도에서 플랜트 그립의 정상 선회 한계 대비 |v·r|. 1.02 이하, 콘 0, 코스 이탈 0이라 낮은 그립에서도 한계 밖 이탈은 없습니다.
- 스택의 계측(추정 코스)과 GT 계측의 차이는 0.02 s 이하입니다.
- FSK 배치는 결승 마커 뒤에 탈출 차선 콘이 없어서 대체 정지선(결승 + 6 m)을 씁니다.
- 고친 것(mock 플랫폼): `dyn_platform`의 stamp가 정수 초 바로 아래(k/60의 부동소수)에서 1 s 이르게 나왔습니다(sec = n − 1, nanosec 0). 고치기 전 mock 회차는 바퀴 시간이 최대 1 s 틀렸습니다.
- ACL 배치에서 정지 제어는 추정 정지선 기준으로 매번 0.83–0.84 m 뒤(여유 0.74 m + 제동 끝)에 섭니다. GT 기준 차이는 지도의 정지선 오차입니다: 21.46–22.31 m(GT 21.5 m). ×0.7 b는 탈출 차선 끝 콘 하나가 0.8 m 멀리 지도에 들어가 GT 기준 0.07 m만 남았습니다(아래 남은 문제).
- ACL ×1 a 회차 하나는 `as_early_go_ignored`만 실패했습니다: 부하로 DSMS 켬 → CHECK 전이가 1 s 넘게 걸려 시험용 조기 출발 버튼이 OFF에서 눌렸습니다. 이제 CHECK를 확인하고 누릅니다(`realcar_bringup`).

**결과 게임** (ACL `acl_proving_ground-all`, 2026-12-04 18:30–19:54, 게임 락, 실차 스택은 `--game`, 기준은 GT 상태 `drive.py` mpc_full + EPS 프로파일. fa·fb·가속·GT 기준 최종 회차는 주 릴레이(19:50–19:54), i·j는 L2 릴레이(59.9 fps, 같은 조건). fa·fb·i·j는 정지 단계의 PI·저속 접근·힌트 수정과 요 외란 규칙(위) 전 코드, g는 최종 코드입니다.)
| 실행 | 그립 저장소 | 계측 합(기록) | GT 바퀴 R2 / L2 | 모델 한계 시간 대비 | R1 → R2 시작의 grip / sd | 정지: 코 − 마지막 콘(GT) |
|---|---|---|---|---|---|---|
| 사용자 시연(변경 전) | 빈 저장소 | 15.85 s (그때는 4바퀴 31.64 s만 보고) | 7.99 / 7.86 s | 63 % | 0.70 / 0.20 → 0.70 / 0.20 | 교차점 3 m 뒤(결승 전)에서 정지 |
| 실차 스택 fa (최종, 19:50) | 빈 저장소 | 9.694 s, 콘 0 | 4.906 / 4.791 | 103 % | 0.74 / 0.18 → 1.04 / 0.022 | 1.88 m 뒤, 합격 |
| 실차 스택 fb (최종, 19:52) | fa가 남긴 사후분포 | 9.631 s, 콘 0 | 4.841 / 4.783 | 104 % | 1.05 / 0.024 → 1.04 / 0.020 | 0.65 m 뒤, 합격 |
| 실차 스택 g (최종 코드, 20:42) | fb가 남긴 사후분포 | 9.643 s, 콘 0 | 4.867 / 4.769 | 104 % | 1.05 / 0.026 → 1.04 / 0.020 | 0.83 m 뒤, 합격 (요 외란 최대 0.75) |
| 실차 스택 i, j (최종, L2 릴레이) | 저장 / 빈 | 9.611 / 9.656 s, 콘 0 | 4.84 / 4.77, 4.87 / 4.77 | 104 % | 1.04 / 0.020–0.022 | 0.86 / 0.42 m 뒤, 합격 |
| GT 상태 기준(drive.py, mpc_full + EPS) | 공용 저장소 | 9.474–9.489 s, 콘 0 (4회) | 4.80 / 4.67–4.69 | 102–103 % | 1.02 / 0.020 | 최종 코드 0.87 m 뒤 |
| 실차 스택 가속(최종) | 빈 저장소 | 6.263 s, 콘 0 | - | - | - | - |

- 모델 한계 시간: 식별 모델 v3의 정상 선회 한계(`steady_ay_max`)로 그 회차의 GT 반경을 두 바퀴 도는 시간. 게임 차가 모델보다 약 7 % 더 붙어서(μ̂ 1.07) 100 %를 넘습니다.
- 실차 스택은 GT 상태 기준보다 1.5–2.3 % 느립니다(F2가 본 차이와 같은 크기, 아래 남은 문제). 사용자 시연 대비 계측 합 15.85 → 9.61–9.69 s.
- 빈 저장소 회차도 R2 시작(첫 계측 바퀴)에서 이미 sd 0.022로 배웠습니다. 저장된 사후분포 회차와 기록 차이는 0.06 s입니다.
- 중간 코드 회차(18:30–18:56, a–e)는 정지가 실패했습니다: MPC의 속도 추종이 제동 곡선보다 늦어 1.3–3.5 m 넘음(정지 단계로 일찍 넘기고 그 단계가 곡선을 따르게 고침), trim의 정지 단계가 옛 방식(0.6 이상 제동)이라 결승 전에 섬, 지도에 탈출 차선 끝 콘이 늦게 들어와 대체 구역을 씀(정지 단계에서도 코스 노드 갱신을 적용하고 대체 구역 6 m로 고침). 그 회차들의 계측 합은 9.56–9.68 s로 최종과 같습니다.
- 같은 시간대 GT 기준 1회는 MPC 풀이가 60 ms 기한을 계속 넘겨(기계 부하) trim 폴백으로 바뀐 뒤 코스를 벗어났고(DNF), 실차 스택 2회는 GT odom이 끊겨(`stale_ground_truth`) 중단됐습니다. 이 변경과 무관한 부하·게임 쪽 문제로 보고, 표에서 뺐습니다.

**남은 문제.**
- 실차 스택이 GT 상태 기준보다 1.5–2.3 % 느립니다. F2의 cones 패키지 기록(`f2_skid_*`)을 보면 그립 사후분포 때문이 아닙니다: 추정 상태 회차의 계획 그립(1.02–1.07)과 v_ref는 GT 회차와 같거나 높고, MPC가 v_ref보다 1–4 % 낮게 달립니다(GT 회차 1.2 %). MPC가 믿는 앞 슬립각은 모든 회차에서 비슷하지만(5.1–5.5°) 추정 상태 회차의 실제 앞 슬립각이 0.5–0.6° 낮습니다. 추정 vy의 잡음(0.07 m/s, 11 m/s에서 슬립각 0.4°)이 슬립각 한계에 여유처럼 작용하는 것으로 보입니다. 후보: MPC 초기 상태의 vy 평활(추정기 쪽), 첫 단계의 슬립각 한계를 soft로. 이 작업에서는 고치지 않았습니다(`data/notes/g1/f2_cones_speed.md`).
- 대체 정지선(결승 + 6 m)과 정지 여유 하한(0.3 m)은 가정입니다. KSAE 배치도로 확인해야 합니다. 추정 지도의 정지선은 실제보다 −0.04–+0.81 m 어긋났습니다. 처음 지도에 들어간 먼 콘 하나의 오차(0.8 m)가 정지 여유의 위치 몫(0.3 m)보다 커서 GT 기준 0.07 m까지 줄었습니다. 후보: 정지선을 양쪽이 짝을 이룬 마지막 콘 쌍으로(한쪽 콘이 아직 없으면 너무 일찍 섬), 또는 콘별 관측 수가 적으면 여유를 키우기.
- 부하가 크면 리스·MPC 기한 초과(게임 GT 기준 DNF 1회, mock의 disarm 지연 1회)가 났습니다. 이 변경과 무관해 보이지만 확인하지 않았습니다.

## 14. B1: 실차에서 동작하는 트랙션 컨트롤 (측정 슬립비, `apps/laplab/slipmeas.py`)

실차에는 `slip_ratio`가 없습니다. car_bridge는 `WheelState.slip_ratio`를 NaN으로 내므로(docs/16 §2) MPC의 TC(`mpc_tc_slip`)가 꺼졌습니다. 이 절은 차가 재는 것만으로 슬립비를 만들고, 그것이 출발을 늦추지 않는지(잘못된 개입이 없는지) 확인합니다. 게임의 출발은 토크 한계이고 슬립이 작아서(C2), 더 빠른 출발은 목표가 아닙니다.

### 14.1 방법

- 입력: 휠속도 4개와 앞바퀴 각(조향 엔코더), 보정된 유효 회전반경(`localization.py calibrate`), 추정 속도(`localization.py`의 EKF 또는 INS)와 그 vx σ, IMU의 ax.
- 각 바퀴 중심의 바퀴 방향 속도 v_l = (vx − r·wy)cos δ + (vy + r·wx)sin δ, 슬립 속도 v_s = ωR − v_l.
- **여백:** m = k·√(σ_v² + (σ_ω R)² + (σ_R ωR)²) + |ax|·τ. 슬립비는 여백을 넘는 부분만 셉니다: κ = sign(v_s)·max(0, |v_s| − m) / max(|v_l|, v_floor).
  - 네 바퀴를 모두 굴리므로 자유롭게 구르는 기준 바퀴가 없습니다. 기준은 추정 vx이고, 그 오차가 네 바퀴 슬립에 한꺼번에 들어가며 속도로 나뉩니다. 정지 근처에서는 0.1 m/s 오차가 슬립비 0.1(1 m/s 바닥에서)이고, 목표의 3분의 1입니다.
  - 그래서 κ는 "측정이 자기 불확실성을 넘어 보여 주는 슬립"(k σ 하한)입니다. 이것으로 자르면 추정 오차로는 스로틀을 자르지 않습니다. 진짜 헛돎은 슬립 속도가 수 m/s라서 여백을 바로 넘고, 여백이 가리는 것은 걷는 속도 아래에서만 의미 있는 수십 cm/s의 슬립입니다.
- 항목(게임에 맞춘 값 없음):
  - σ_v: 추정기 자신의 vx σ(위치추정 노드가 이제 `twist.covariance`에 u, v 공분산을 냅니다; INS의 twist 공분산), 없으면 0.1 m/s.
  - σ_ω: 휠속도 센서 잡음(realcar.NOISE). σ_R: 보정 뒤 남는 회전반경 오차(localization.SENSORS, 상대값).
  - |ax|·τ: 휠속도와 속도 추정은 같은 순간에 샘플되지 않습니다(다른 센서·메시지, 필터 지연). 출발의 ax에서 그 시간 동안 속도가 ax·τ만큼 바뀝니다. τ = 센서 한 프레임(1/60 s).
  - k = 3(단측 3σ), v_floor = 1 m/s(DynEnv 자신의 슬립비 `v_eps`, 위치추정기와 같음).
- **슬립 소스 옵션** `game` | `measured`:
  - `game`: 플랫폼이 내는 슬립비(게임·DynEnv의 채널, 실차는 NaN → TC 꺼짐). GT 상태로 달리는 기본 구성에서는 이전과 같습니다.
  - `measured`: 위의 방법.
  - 기본값: 주행기가 참 상태를 보면 `game`, 추정을 보면 `measured`(게임에서 `--odom`이 추정, `FusionEnv`의 비특권 모드, 실차).
  - 쓰는 곳: `drive.py --slip auto|game|measured`(`--est-model`이 있으면 그 모델의 바퀴 위치와 반경 × `--wheel-cal`), `ros_env.AcRosEnv(slip=..., slip_geom=...)`, `localization.FusionEnv(slip=...)`, bench 조건 키 `slip`.
  - car_bridge 쪽 요구는 계약 그대로입니다: `WheelState.angular_velocity_radps`와 `steering_angle_rad`, odom(추정 또는 INS)의 twist와 공분산, `VehicleState.acceleration_base_mps2`. ax가 NaN이면 추정 vx의 차분을 씁니다.
- 바뀐 동작: 이전에는 추정 odom으로 달릴 때(L1) 슬립비를 `(ω·WheelState.radius_m·scale − vx) / max(vx, 1)`로 계산했습니다. 여백이 없었고, 회전반경은 `--wheel-cal`의 기준(추정기 모델의 반경)과 다른 게임의 `radius_m`(모델 반경보다 3.6 % 큼)을 썼습니다.
- 로그: MPC 프레임 로그에 TC가 본 최대 슬립비(`tc_slip`)와 그 프레임의 요청 절단(`tc_req`)을 더했습니다.

### 14.2 L1 게임 기록에서 본 문제

L1의 게임 Accel(2026-12-04, `cones` / `gnss`, 이전 방식)을 다시 보았습니다.

- 출발 0.3 s 안에 TC가 스로틀을 최대 0.68(`cones`), 0.56(`gnss`)까지 잘랐습니다. 그때 게임의 슬립비는 0.10 아래였습니다(목표 0.3). GT 상태 주행에서는 TC가 한 번도 개입하지 않았습니다.
- 원인: 출발 동안 추정 vx가 참값보다 0.11–0.15 m/s 낮았습니다. 거의 한 프레임 전의 참 vx(ax ≈ 7 m/s²에서 한 프레임 = 0.12 m/s)입니다. 1 m/s 바닥에서 이것만으로 슬립비 +0.1이고, 회전반경 차이가 더해졌습니다.
- 그 두 조건의 GT 대비 +0.6 %, +0.2 %(docs/07 §8.4) 일부가 이 잘못된 개입입니다.

### 14.3 DynEnv (L1 구성: v2 플랜트, ACL Accel, MPC 풀스택 + EPS, `mpc_tc_slip` 0.3)

조건마다 seed 4개(참 상태 조건은 결정적이라 1회). "잘못된 개입"은 플랜트의 참 휠속도 슬립(이완 없음)이 목표 아래이고 직전 0.15 s 동안도 목표 아래일 때 시작한 절단입니다. "자른 양"은 그런 프레임에서 잘린 스로틀의 시간 적분(s)입니다. 기준은 참 상태 + 게임 슬립 TC입니다. DynEnv v2의 게임 슬립 채널은 0.2 m 이완 길이만큼 늦습니다.

| 그립 | 조건 | 75 m 시간 (평균, 최대) | 기준 대비 | 최대 / 평균 참 슬립 | 잘못된 개입 (합) | 잘못 자른 양 | vx 오차 RMS (출발 2 s) |
|---|---|---|---|---|---|---|---|
| ×1.0 | 참 상태 + 게임 슬립 (기준) | 7.246 | | 1.83 / 0.036 | 0 | 0.007 | |
| | TC 끔 | 7.163 | −1.15 % | 2.94 / 0.071 | | | |
| | 참 상태 + 참 슬립 (지연 없는 슬립을 아는 경우) | 7.208 | −0.54 % | 1.85 / 0.033 | 0 | 0.001 | |
| | `cones` measured | 7.225 (7.230) | −0.30 % | 1.85 / 0.032 | **0** | 0.001 | 0.018 |
| | `cones*2` measured | 7.227 (7.234) | −0.27 % | 1.85 / 0.032 | **0** | 0.001 | 0.027 |
| | `gnss` measured | 7.215 (7.218) | −0.43 % | 1.85 / 0.033 | **0** | 0.001 | 0.016 |
| | `gnss*2` measured | 7.220 (7.226) | −0.37 % | 1.85 / 0.032 | **0** | 0.001 | 0.025 |
| | `cones` 여백 없음 (이전 방식) | 7.214 (7.223) | −0.44 % | 1.84 / 0.028 | **4** | 0.004 | 0.018 |
| | `cones*2` 여백 없음 | 7.225 (7.248) | −0.30 % | 1.77 / 0.028 | **3** | 0.006 | 0.028 |
| | `cones` + 게임 슬립 | 7.262 | +0.22 % | 1.83 / 0.036 | 0 | 0.007 | 0.018 |
| ×0.85 | 참 상태 + 게임 슬립 (기준) | 7.880 | | 14.1 / 0.289 | 0 | 0.035 | |
| | 참 상태 + 참 슬립 | 7.263 | −7.8 % | 7.30 / 0.120 | 0 | 0.002 | |
| | `cones` measured | 7.283 (7.319) | −7.6 % | 7.30 / 0.123 | 0 | 0.002 | 0.024 |
| | `cones*2` measured | 7.284 (7.295) | −7.6 % | 7.30 / 0.125 | 0 | 0.001 | 0.037 |
| ×0.71 | 참 상태 + 게임 슬립 (기준) | 8.678 | | 22.3 / 0.626 | 0 | 0.052 | |
| | TC 끔 | 7.160 | −17.5 % | 45.1 / 5.68 | | | |
| | 참 상태 + 참 슬립 | 7.607 | −12.3 % | 8.39 / 0.233 | 0 | 0.001 | |
| | `cones` measured | 7.573 (7.587) | −12.7 % | 8.39 / 0.248 | 0 | 0.001 | 0.033 |
| | `cones*2` measured | 7.567 (7.569) | −12.8 % | 8.39 / 0.248 | 0 | 0.001 | 0.035 |
| | `gnss*2` measured | 7.558 (7.564) | −12.9 % | 8.39 / 0.246 | 0 | 0.001 | 0.030 |

- **수용 기준(게임 슬립 TC 대비 +1 % 안, 잘못된 개입 0)을 모든 측정 조건이 만족합니다.** 그립 ×1.0에서 measured 16회 모두 잘못된 개입 0이고, 시간은 기준보다 0.2–0.4 % 빠릅니다. 여백 없는 이전 방식은 8회 중 7회 출발 0.1 s 무렵에 잘못 잘랐습니다.
- measured가 게임 슬립보다 빠른 것은 게임 채널이 이완 길이만큼 늦기 때문입니다. 지연 없는 참 슬립으로 자르는 경우(측정이 낼 수 있는 상한)와는 ±0.4 % 안입니다. 그립이 낮을수록 이 차이가 커져서(게임 슬립은 늦게 잘라 바퀴가 슬립비 14–22까지 헛돔) measured가 7–13 % 빠릅니다.
- 낮은 그립에서는 TC가 슬립을 잡습니다(×0.71 평균 슬립 5.7 → 0.25). 다만 이 DynEnv에서는 TC를 끈 쪽이 더 빠릅니다. 13.5에서 본 대로 목표(0.3)와 TC 규칙 자체의 문제이고 슬립 소스와는 무관합니다(참 슬립 TC도 같음).
- EKF의 vx σ는 출발 중 0.03–0.06 m/s였고, 실제 오차 최대 0.04–0.07 m/s보다 크거나 비슷했습니다(일관). 여백은 0.2–0.33 m/s였습니다.
- 합성 모델(`dynenv.default_params`)에서는 슬립 채널에 이완이 없어서 게임 슬립 = 참 슬립입니다. 그립 ×0.65 출발에서 measured(`cones*2`)는 참 슬립 TC보다 +2.3 % 느렸습니다. 여백이 헛돎을 한 프레임쯤 늦게 보는 값이고, 바퀴를 잡는 대가입니다(평균 슬립 2.83 → 0.11).
- 실험 스크립트는 로컬(`data/notes/b1/tc_accel.py`)입니다.
- **기능 시험:** `tests/python/test_tc_slip.py`. 합성 모델, accel_std, `cones*2` 추정 상태에서 MPC로 출발합니다. 참 상태 기준 대비 +1 % 안, 잘못된 개입 0(seed 3개), 그립 ×0.65에서 TC가 슬립을 잡고(TC 끔 대비 평균 슬립 1/10 아래) 잘못된 개입 0. 대조로 같은 주행을 여백 없이 돌리면 잘못된 개입이 생겨야 합니다(시험이 실제로 잡아내는지 확인).

### 14.4 게임 확인 (2026-12-04 12:53–13:02, ACL Proving Ground All, KSAE, 한 슬롯)

L1의 구성 그대로(docs/07 §8.4: MPC 풀스택, 그립 저장소 데운 시작, EPS, 인지 코스 `perception_course.py`)입니다. 위치추정 노드(`cones` / `gnss`, NOISE 1배)가 vx를 내고, 주행은 `drive.py --odom /ac/estimation/odom --slip measured --est-model <v2> --wheel-cal <cal>`입니다. 기준은 같은 슬롯의 GT 상태 + 게임 슬립 TC입니다. 조건마다 2회입니다. "참 슬립"은 게임의 슬립 채널입니다.

| 종목 | 조건 | 시간 (s) | 기준 대비 (평균) | 콘 | DNF | TC 개입 (잘못된 개입) | 게임 슬립 최대 | TC가 본 슬립 최대 | vx 오차 RMS (출발 2 s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accel | GT + 게임 슬립 | 7.089, 7.104 | | 0 | 0 | 0 (0) | 0.12–0.14 | 0.12–0.14 | |
| | `cones` + measured | 7.113, 7.092 | +0.08 % | 0 | 0 | 0 (0) | 0.13–0.14 | 0.14 | 0.02–0.03 |
| | `gnss` + measured | 7.096, 7.097 | +0.00 % | 0 | 0 | 0 (0) | 0.14 | 0.15–0.17 | 0.02 |
| Skidpad | `cones` + measured | 21.084 (콘 1), 20.085 | (L1 GT 19.756 / 19.981) | 1 | 0 | 0 (0) | 0.14 | 0.16 | |

- **Accel은 수용 기준(콘 0, DNF 0, +1 % 안)을 만족합니다.** 측정 슬립 TC는 한 번도 개입하지 않았고(요청 0), L1의 이전 방식(14.2: 출발에서 최대 0.68 절단, +0.6 %)과 달리 시간이 기준과 같습니다. 게임의 출발 슬립은 0.14 아래라 TC가 할 일이 없습니다(C2와 같음).
- 이번 슬롯의 추정 vx 오차는 출발 2 s에서 RMS 0.02–0.03 m/s였습니다. L1 기록의 한 프레임 지연(0.11–0.15 m/s)은 보이지 않았습니다.
- `gnss` 첫 회차 전에 명령 lease 시간 초과(`disarmed:TIMEOUT`)로 두 번 다시 시작했습니다. 회차 결과에는 영향이 없습니다. 원인은 12.5에 있습니다(주행 중 CPU 굶음과 재무장 프레임의 예비 로드).
- **Skidpad(L1의 최종 stamp 순서 버퍼를 처음 주행에서 확인):** 1회차에 콘 1개를 쳤고 둘째 바퀴가 느렸습니다(5.40 s, 보통 4.85–4.93 s). 2회차는 콘 0, L1 GT 기준 평균 대비 +1.1 %입니다.
  - TC 때문이 아닙니다. 두 회차 모두 TC 요청이 0이었습니다(측정 슬립 최대 0.16, 목표 0.3).
  - 위치추정 횡오차가 회차 RMS 10–11 cm(최대 24–31 cm)로, L1의 게임 주행(7–8 cm, 최대 16–19 cm)보다 큽니다. 2초 구간 RMS가 첫 바퀴 끝(12–14 s)에 15–22 cm까지 올라갑니다. vx 오차 RMS는 0.27–0.29 m/s(L1 0.26–0.27)입니다.
  - 그래서 Skidpad 수용 기준(콘 0)은 이번 2회로는 만족하지 못했습니다. docs/07 §8.4의 미해결(게임 Skidpad `cones` 횡오차가 DynEnv보다 큼)이 더 커진 것으로 보입니다.
- 슬롯 운영 실수: 노드 수명이 고정(`--seconds`)이라 마지막 주행이 끝난 뒤(13:01:47) 13:02:56까지 위치추정 노드와 코스 노드가 domain 43에 남아 있었습니다. 그사이 시작된 S2의 `s2_game_mission` 에피소드의 reset을 두 노드가 받았습니다. S2의 그 주행이 `/ac/perception/course`나 `/ac/estimation/odom`을 읽었다면 이 노드들의 출력이 섞였을 수 있습니다. 다음에는 주행이 끝나면 노드를 바로 끝내야 합니다.

## 15. R1: 미끄러짐에서 회복하기 (회복 벤치마크, `mpc_recover`)

언더스티어·오버스티어에서 차를 되찾는 조향·제동·스로틀을 어떻게 얻을지에 대한 첫 단계입니다. 순서는 (1) 회복 벤치마크, (2) 모델 기반 NMPC 회복(이 절), (3) 특권 교사 → 학생 증류(15.6, 계획만), (4) RL입니다.

### 15.1 지금 MPC가 미끄러짐에서 하던 일 (확인)

- 모델(`model_st.st_terms`)은 이미 필요한 물리를 대부분 가졌습니다.
  - 피크 이후 횡력이 줄어드는 타이어: Magic Formula의 형상 계수 C > 1(두 축 모두). 앞 횡력은 피크 슬립의 2배에서 피크의 95 %, 4배에서 88 %입니다(v2 적합).
  - 결합 슬립: 축의 종력이 횡력을 마찰 타원으로 줄입니다(Fy = Fy0 √(1 − ρ²)).
  - 하중 이동: 종방향은 있습니다(제동하면 앞 횡력 한계가 커짐, 앞 축 하중이 16 % 늘어나는 제동에서 +20 %). 횡방향(klt)은 적합 결과가 거의 0입니다.
  - 상태에 vy와 r이 있으므로 sideslip도 있습니다.
- 없던 것: **종력이 마찰로 제한되지 않았습니다.** 요구 Fx가 그대로 축 힘이 되고, 마찰 타원 제약(soft)만 그것을 막았습니다. 미끄러짐에서 제약이 이미 깨져 있으면 계획은 낼 수 없는 제동력을 씁니다.
- 제약은 한계 안에 머물도록 설계되어 있습니다(슬립각 ≤ 0.9 × 피크, 타원 ≤ 1). 차가 이미 그 밖에 있으면 첫 노드부터 L1 슬랙이 커지고, 0.4 s 안 슬랙이 0.6을 넘으면 trim으로 넘깁니다.
- `mpc_slide_deg`(기본 3°): 뒤 슬립각이 한계 + 3°를 넘으면 풀이 자체를 하지 않고(STATUS_SLIDE) trim 주행기에 맡깁니다. 그런 상태의 QP가 최대 반복 뒤 NaN이 되었기 때문입니다. 그래서 미끄러짐 회복은 사실상 경로 추종기(trim)의 몫이었습니다.
- 그립 사후분포(13.2)는 상태가 순간적으로 바뀌면(측정 vy가 한 프레임에 1 m/s 뜀) dvy/dt를 횡가속으로 읽어 그립을 크게 올렸습니다. 그 뒤 속도 목표가 올라가 차가 바깥으로 밀렸습니다(아래 β −5°의 콘 46개 원인).

### 15.2 벤치마크 (`apps/laplab/recovery.py`)

```
pixi run python apps/laplab/recovery.py run --ctrl mpc_old,mpc_new,trim --seeds 3 --workers 5 --out r1_full
pixi run python apps/laplab/recovery.py report bridge/recordings/bench/r1_full/results.json
```

- 실차 스택 그대로 주행합니다: 추정 상태(`est=st`), 그립 사후분포(k 1.5), TC 0.3, `mpc_a_lat` 0(`spec_stack.mpc_params`와 같고, 그립 저장소만 끔). 플랜트와 MPC 모델은 v2(없으면 합성 모델), 코스는 합성 KSAE 배치(`skidpad_std`, `accel_std`)입니다.
- 교란은 플랜트의 참 상태에 한 번 넣습니다. 제어기는 추정기를 통해서만 봅니다. seed는 넣는 위치를 0–10 m 옮깁니다.

| 시나리오 | 교란 |
|---|---|
| `straight_beta5/10/15` | Accel 직선 40 m에서 속도 벡터를 차 방향에서 β만큼 돌림(속도 크기 유지) |
| `ring_beta+5/10/15` | 스키드패드 R2 중간에서 같은 것, + = 꼬리가 선회 바깥(오버스티어 자세) |
| `ring_beta-5/10` | − = 앞이 선회 바깥(앞 슬립각이 피크를 크게 넘음, 언더스티어 자세) |
| `ring_yawkick` | 요레이트 +0.6 rad/s(꼬리 바깥 방향) |
| `ring_patch60`, `ring_patch80` | 15 m 구간 노면 그립 ×0.6, ×0.8 |
| `skid_overspeed` | 링 진입 직전 속도 ×1.25(횡가속 요구 ×1.56) |
| `ring_throttle` | 링에서 플랜트 스로틀을 0.25 s 동안 1로 고정(파워 온). 이 차는 네 바퀴 구동(앞 구동 몫이 절반보다 조금 작음)이라 언더스티어가 됩니다 |
| `accel_launch_spin` | 그립 ×0.7, TC 끔 출발(헛돎) |

- 지표(참 상태, 교란 뒤 5 s 창). 문턱은 물리나 규정 값이고 맞춘 값이 아닙니다.
  - 회복 시간 t_rec: |β − β_ref| < 2°이고 |r − vx κ| < 0.1 g / vx(그 속도에서 1 g 선회에 필요한 요레이트의 10 %)가 0.5 s 이어지는 첫 시각. β_ref는 교란 전 1 s의 평균 sideslip(정상 선회에도 sideslip이 있음), 직선은 0.
  - 최대 |β − β_ref|, 경로에서 최대 횡편차, 스핀(|β| > 30° 또는 경로 방향과 90° 넘게 어긋남), 콘·DNF(코스 타이머, 규정), 그 창에서 누가 몰았는지(MPC / tail / trim 비율).

### 15.3 MPC 회복 (`mpc_recover` 1, 기본 0 = 이전 그대로)

- **회복 깔때기(`MpcDriver._funnel`).** 측정 상태가 미끄러짐이면(한 축이라도 피크 슬립각을 넘거나 마찰 타원 밖) 각 노드의 한계를 측정값에서 시작해 닫습니다.
  - 뒤 슬립각과 마찰 타원: 한계 + 1.2 × 초과량 × exp(−t / τ), τ = `mpc_recover_tau` 0.3 s(차체 요·횡 운동의 시간 규모). 뒤 슬립은 조향으로 바로 바꿀 수 없고 차체가 돌아야 하기 때문입니다.
  - 앞 슬립각: 조향 속도 한계(ddelta_max)로 초과량을 없애는 시간에 선형으로 닫습니다. 앞 슬립은 조향이 직접 정하므로, 언더스티어에서 조향을 더 하지 않고 피크 쪽으로 되돌립니다. 처음에는 τ로 닫았더니 계획이 피크를 넘은 채 조향을 더 했습니다(`ring_throttle`에서 앞이 미끄러진 채 조향 −0.35 rad).
  - 계획 한계(0.9 × 피크)와 피크 사이는 미끄러짐이 아니므로 깔때기를 열지 않습니다. 한계 주행은 그대로입니다.
  - 깔때기는 노드별 런타임 파라미터(lam, alim_f, alim_r)라 빌드를 바꾸지 않습니다(`MpcSolver.lim_nodes`).
- **마찰로 제한되는 종력(`w_fxsat`, OCP 파라미터).** 축 종력 = Dx · z / (1 + z⁶)^(1/6), z = 요구 / Dx(|z| ≤ 0.5에서 0.3 % 안). 하중을 옮기는 ax도 차 전체의 정지 마찰로 제한합니다. 마찰 타원 제약은 요구값(z)으로 계산해 낼 수 없는 제동을 계속 벌합니다. 처음에는 포화된 힘으로 계산했는데, 그러면 한계 넘는 제동이 공짜가 되어 계획이 약 1 g로 제동했고(제동의 대부분이 앞) 앞 횡력이 무너졌습니다. 가중치 0이면 이전 식 그대로입니다(같은 식, 같은 적합). 가중치는 깔때기가 열린 동안만 1입니다. 늘 켜 두었더니 합성 모델 Skidpad가 2.3 % 느렸습니다(출발·제동 구간이 마찰 근처라 계획이 다른 차를 봄).
- **풀이.** 미끄러짐이 시작되는 프레임(계획이 예측하지 못한 교란)은 웜스타트를 측정 − 예측만큼 옮기고(깔때기와 같이 사라짐) SQP 5회, 깔때기가 열려 있는 동안 2회. 깔때기가 열린 동안은 슬랙 폴백을 하지 않습니다(슬랙은 그때 RTI 선형화의 산물이고, trim은 경로만 따라갑니다). STATUS_SLIDE 차단은 뒤 슬립 30°(`mpc_recover_max_deg`, 벤치마크의 스핀 문턱) 너머에서만.
- **그립 증거.** 깔때기가 열린 동안은 그립 증거로 쓰지 않습니다(미끄러짐에서 낸 횡가속은 사후분포가 말하는 한계가 아님). 한 프레임의 횡가속이 그립 1 모델 한계의 2배를 넘으면 상태가 뛴 것으로 보고 버립니다(추정 재설정, 충격, 게임 텔레포트). k = 1.5 등 사후분포 설정은 그대로입니다.
- 실차로 옮길 수 있는지: 모두 추정 상태와 차 모델만 씁니다. 참 μ, 참 슬립은 쓰지 않습니다.

### 15.4 결과 (DynEnv v2, seed 3개, 2026-12-04)

| 시나리오 | 기존 MPC: 회복 / t_rec 중앙값 / 최대 편차 / 콘 / DNF / trim 비율 | 새 MPC | trim 단독 |
|---|---|---|---|
| straight_beta5 | 3/3, 0.28 s, 0.07 m, 0, 0, 0 | 3/3, 0.07 s, 0.07 m, 0, 0, 0 | 3/3, 0.08 s, 0.10 m |
| straight_beta10 | 3/3, 0.80 s, 0.22 m, 0, 0, 0 | 3/3, 1.12 s, 0.23 m, 0, 0, 0 | 3/3, 0.53 s, 0.31 m |
| straight_beta15 | 3/3, 1.38 s, 0.53 m, 0, 0, 0.09 | 3/3, 1.28 s, 0.49 m, 0, 0, 0.02 | 3/3, 1.62 s, 0.67 m |
| ring_beta+5 | 3/3, 0.93 s, 0.42 m, 0, 0, 0 | 3/3, 0.93 s, 0.41 m, 0, 0, 0 | 3/3, 0.08 s, 0.35 m |
| ring_beta+10 | 3/3, 1.68 s, 0.78 m, 3, 0, 0.09 | 3/3, 1.40 s, 0.73 m, 3, 0, 0 | 3/3, 0.18 s, 0.35 m |
| ring_beta+15 | 2/3, 2.03 s, 1.40 m, 4, 0, 0.16 | 3/3, 1.60 s, 1.15 m, 4, 0, 0 | 3/3, 0.27 s, 0.34 m |
| ring_beta-5 | 3/3, 1.12 s, 1.77 m, **46**, 0, 0.01 | 3/3, 0.50 s, 0.24 m, **0**, 0, 0 | 3/3, 0.05 s, 0.35 m |
| ring_beta-10 | 2/3, 1.67 s, 2.57 m, 18, **3**, 0.02 (스핀 1) | 3/3, 0.57 s, 0.42 m, **0**, **0**, 0.01 | 3/3, 0.07 s, 0.35 m |
| ring_yawkick | 3/3, 0.60 s, 0.39 m, 0, 0, 0 | 3/3, 0.63 s, 0.32 m, 0, 0, 0 | 3/3, 0.10 s, 0.35 m |
| ring_patch80 | 0/3, -, 0.92 m, 6, 0, 0 | 0/3, -, 0.92 m, 6, 0, 0 | 3/3, 0.00 s, 0.35 m |
| ring_patch60 | 0/3, -, 3.48 m, 5, 3 (스핀 3) | 0/3, -, 2.26 m, 6, 3 (스핀 3) | 3/3, 0.00 s, 0.38 m |
| skid_overspeed | 3/3, 2.17 s, 0.30 m, 0, 0, 0.05 | 3/3, 2.17 s, 0.45 m, 0, 0, 0.04 | 0/3, -, 0.67 m, 1 |
| ring_throttle | 2/3, 2.08 s, 1.27 m, 5, 0, 0.12 | **1/3**, 2.33 s, 2.16 m, **7**, 0, 0.08 | 3/3, 0.67 s, 0.34 m |
| accel_launch_spin | β < 0.1°, 75 m 시간 같음 | 같음 | |

- **앞 자세 교란(β −5°, −10°)은 확실히 좋아졌습니다:** 콘 46 → 0, DNF 3 → 0, 회복 1.1–1.7 s → 0.50–0.57 s. 주된 원인은 그립 증거 쪽(상태가 뛴 프레임을 높은 μ로 읽어 속도 목표가 올라감)이고, 깔때기는 미끄러지는 동안 MPC가 계속 몰게 합니다.
- 꼬리 자세(β +10°, +15°): 새 MPC가 trim으로 넘기지 않고 끝까지 몰며, 회복이 17–21 % 빠르고 편차가 작습니다. 콘은 같습니다.
- 마찰 패치: ×0.8, ×0.6 모두 두 MPC가 같습니다. 이 MPC는 모델 한계의 약 100 %로 달리므로, ×0.6에서는 횡가속 요구가 그 노면 한계의 167 %이고 3 m 차선 안에서 속도를 23 % 줄일 시간(15 m)이 없습니다. trim은 같은 곳을 모델 한계 횡가속의 약 58 %로 지나가므로(속도 약 76 %) 아무 일이 없습니다. 이 시나리오는 회복이 아니라 여유의 문제입니다.
- **나빠진 것: `ring_throttle`.** 스로틀 고정(차가 0.25 s에 약 +12 % 빨라져 앞이 포화)이 풀린 뒤 새 MPC는 회복 1/3(기존 2/3), 콘 7(기존 5), 최대 편차 2.16 m(기존 1.27 m)입니다. DNF는 둘 다 0입니다. 앞이 미끄러진 동안 제동이 기존보다 셉니다(제동의 대부분이 앞이라 앞 횡력을 먹음). 깔때기가 열리면 슬랙 폴백이 없어 trim으로 넘어가지 않는 것도 한 몫으로 보입니다(기존은 trim과 번갈아 몰았음). 남은 문제(15.7)입니다.
- trim 단독이 링에서 가장 빨리 회복하는 것은 trim이 모델 한계의 약 76 % 속도로 달리기 때문입니다(기록이 MPC보다 32 % 느림). 같은 교란이 trim에는 한계 안의 일입니다.

**풀이 시간**(acados time_tot, 이 PC, 4–5 worker 병렬): 기존 p50 2.04 ms, 회차별 p99 중앙값 4.05 ms(최대 14.2), 최대 27.1 ms; 새 MPC p50 1.95 ms, p99 중앙값 4.07 ms(최대 6.9), 최대 17.5 ms. 교란 창 안 p99 최대 12.3 ms. 0.1 s 기한 안입니다(5회 반복 프레임 포함).

**정상 주행 회귀 없음**(같은 하네스, 같은 플랜트): Skidpad 기록 −0.02 %, 콘 0; Accel 75 m 시간 차이 0.000 %, 콘 0. 정상 주행에서는 미끄러짐 판정(피크 슬립 초과)이 서지 않아 깔때기가 열리지 않습니다. 합성 모델은 `test_recovery`가 같은 비교를 합니다(0.5 % 안).

**기능 시험:** `tests/python/test_recovery.py`(slow, 합성 플랜트·모델): β −10°에서 기존은 코스 이탈, 새 MPC는 1 s 안 회복·콘 0·편차 0.75 m 미만·MPC가 95 % 이상 몲; β +15°에서 기존은 코스 이탈, 새 MPC는 완주하고 3 s 안 회복; 교란 없는 Skidpad 기록 차이 0.5 % 안.

**게임 확인**은 15.9에 있습니다. SimCommand에 초기 속도(`vx`, `vy`)와 `SET_VELOCITY` 킥이 생긴 뒤(G2, docs/02 "초기 속도")에 했습니다.

### 15.5 이 절에서 쓰지 않은 것

- Beal & Gerdes(2013)의 요레이트 한계(|r| ≤ μg / vx)를 OCP 제약으로 넣지 않았습니다. 뒤 슬립 한계가 이미 β 쪽 경계선(β ≤ α_r,sat + l_r r / vx)과 같고, 벤치마크에서 요레이트가 넘치는 실패는 보지 못했습니다. 스핀 쪽 실패(패치 ×0.6, 스로틀)가 다시 나오면 다음 후보입니다.

### 15.6 다음: 특권 교사 → 학생 증류 (계획만)

- 교사: 이 MPC(`mpc_recover` 1)에 참 μ(플랜트 그립 × 패치), 참 vy, 참 슬립비를 줍니다. 그립 사후분포와 추정기를 거치지 않으므로, 교란 직후의 "몰라서 생기는" 실패를 교사에서 없앱니다.
- 학생: 센서 이력(IMU, 휠속도, 조향, 명령 이력, 추정 상태)만 보는 망(`apps/laplab/policy/`, docs/11의 특징·계약). μ와 vy는 이력에서 암묵적으로 추정합니다.
- 데이터: `policy/collect.py`의 도메인 무작위화 DynEnv 에피소드에 15.2의 교란을 섞습니다(위치·크기 무작위). DART(조향 0.02, 액추에이터 회차 제외)와 DAgger(`policy/dagger.py`, β 감소)를 그대로 씁니다. 라벨은 교사의 명령입니다.
- 안전 필터는 그대로 둡니다(`policy/gate.py`, 학생이 교사·MPC와 크게 어긋나면 MPC로). 합격 기준은 이 벤치마크(회복률, t_rec, 콘, DNF)로, 교사와 기존 MPC를 같이 돌려 비교합니다.
- 먼저 볼 것: 교사(참 상태)와 이 MPC(추정 상태)의 벤치마크 차이. 차이가 작으면 증류로 얻을 것이 적습니다.

### 15.7 남은 문제

- `ring_throttle` 회귀(15.4): 15.8에 R2의 분석, 15.10에 R3의 수정이 있습니다.
- `mpc_recover`는 R3부터 실차 설정(`spec_stack.mpc_params`)에서 1입니다(15.10). 드라이버 기본값은 0입니다.
- 그립 사후분포는 교란 뒤 다시 배우기 전까지(깔때기가 닫힌 뒤) 교란 전 값을 씁니다. 실제로 노면이 바뀐 경우(패치)에는 늦습니다.
- 게임 확인은 조건마다 1회씩입니다(15.9). 같은 슬롯 방식으로 seed를 늘리고 β −5°, +10°도 돌려 볼 일이 남았습니다. 뒷바퀴 구동 모델(D1)이 들어오면 차를 바꿔 다시 돌립니다.

### 15.8 R2: `ring_throttle` 분석 (고치지 못함, 기본값 그대로 0)

`ring_throttle`의 새 MPC 계획을 프레임마다 찍어 보았습니다(DynEnv v2). 깔때기의 앞 슬립 몫과 마찰 타원의 종력 몫은 액추에이터가 정하는 값입니다. 앞 슬립각은 조향이, 종력 요구는 페달이 정합니다. 그래서 다음 프레임의 측정 초과량은 대부분 계획이 직전 프레임에 낸 명령 자신입니다.

- **앞 슬립 깔때기.** 초과량 × 1.2에서 조향 속도로 닫힙니다. 명령은 첫 노드(한 프레임 뒤)의 값이라, 계획은 측정 초과량을 거의 그대로 다음 프레임에 남길 수 있습니다.
  - SQP를 6회로 늘려 수렴시키면, 계획은 앞을 피크의 2배 넘는 슬립각에 둔 채 조향을 더 하고 세게 제동합니다. 그러면 앞 바퀴가 잠깁니다.
- **반복이 1–2회일 때.** RTI 한 걸음은 피크를 지난 타이어를 선형화합니다. 그쪽 기울기는 음수라 "슬립각을 줄일수록 횡력이 는다"로 읽힙니다.
  - 그래서 계획이 조향을 피크보다 훨씬 아래(거의 0)까지 풉니다.
  - 슬랙 폴백 뒤에는 tail이 그 계획을 다시 냅니다.
  - trim은 이미 바깥으로 밀린 차를 넘겨받습니다. trim의 k_dv 제동이 커지면서 앞이 잠기고 코스를 벗어납니다.
- **마찰 타원 깔때기.** 앞 슬라이드 중 타원 초과는 거의 모두 직전 프레임의 제동 요구(ρ_d)였습니다. 깔때기는 이것을 τ 동안 열어 두었습니다.
- **결과의 갈라짐.** 결과는 프레임 타이밍(부하)에 따라 갈라집니다. 같은 설정에서도 seed 3개 중 스핀이 0–2개 나왔습니다.

시험한 수정. 모두 물리 문턱만 썼고, 새로 맞춘 값은 없습니다.

| 변형 | v2 `ring_throttle`(seed 3개; 기존 MPC: 회복 2/3, 콘 5, 편차 1.27 m) | 합성 모델(시험용 차) |
|---|---|---|
| 타원 초과를 측면 몫(Fx = 0인 타원, τ로 닫음)과 종력 몫(페달 속도로 닫음)으로 나눔 | 1/3, 편차 최대 2.2 m(R1과 같은 수준) | - |
| 앞 슬립·종력 몫에서 여유 1.2 제거 | 반복 수에 따라 스핀·DNF | - |
| 미끄러짐을 τ 동안 유지(모델·웜스타트를 다시 바꾸지 않음) | 나빠짐(DNF) | - |
| 초과가 액추에이터 몫뿐이면 깔때기를 열지 않음 + 깔때기 동안 매 프레임 웜스타트 이동·SQP 5회 | 실행마다 2/3 ↔ 1/3·스핀 | 기존과 같음; β +15°에서 MPC 몫 0.92(trim 0.07) |
| 위 + 깔때기 없이 앞이 피크를 넘으면 trim (뒤 슬립의 STATUS_SLIDE처럼) | **2/3, 콘 5, 1.24 m**, 다른 v2 시나리오 이득 그대로, 정상 Skidpad +0.002 %, Accel 0.000 % | **나빠짐**: `ring_throttle` 미회복(기존 회복), β +15°에서 MPC 몫 0.89 |

- 마지막 변형은 지금 차(v2)의 회귀를 없앴습니다. 하지만 합성 차에서는 회귀를 새로 만들었습니다. 그 차에서는 기존 MPC가 앞 미끄러짐을 계획만으로 잘 넘깁니다. 차마다 반대이므로 실차로 옮길 수 있는 방법이 아니라고 보고, 넣지 않았습니다. 기본값도 바꾸지 않았습니다.
- 다음 후보:
  - 앞이 피크를 넘었을 때 앞 슬립각의 아래쪽 한계(피크 쪽으로만 풀게)를 OCP 제약으로 넣기. 빌드를 바꿔야 합니다. 선형화가 피크 아래로 조향을 푸는 것을 직접 막습니다.
  - 앞 미끄러짐 동안 tail을 쓰지 않기.
  - trim의 k_dv 제동에 앞 잠김 한계 두기. trim에는 ABS가 없습니다.

**그립 저장(K1).** 정지 진입 프레임(`stop_mode` = True)에서 `save_grip()`이 루프 안에서 파일을 읽고 쓰던 일을 작업 스레드로 옮겼습니다.
- 값은 그 프레임에 고정합니다.
- `summary()`(drive.py가 에피소드마다 부름)가 스레드를 기다립니다. 그 뒤에 다음 드라이버가 저장소를 읽습니다.
- 데몬 스레드가 아니므로 바로 종료해도 파일이 써집니다.
- `test_grip_start`가 정지 → summary → 다음 드라이버가 읽는 흐름을 확인합니다.

### 15.9 게임 확인 (G2, 2026-12-04 23:11–23:14, ACL Proving Ground All, KSAE, 한 슬롯)

- 교란 방법: 주행 중 `SET_VELOCITY` 킥입니다. 15.2와 같은 위치(seed 0의 s_inj)에서 속도 벡터를 차 방향에서 β만큼 돌립니다(크기 유지). 킥은 drive override를 놓지 않으므로 MPC가 계속 몹니다. TELEPORT는 override를 놓고 요레이트를 0으로 만들기 때문에 쓰지 않았습니다. CSP에는 차체 각속도 setter가 없어 요레이트는 킥 전 그대로입니다(`ring_yawkick`은 게임에서 못 함). Lua 앱은 다음 프레임에 킥을 확인합니다(세계 속도 오차 0.01–0.20 m/s).
- 실행: `recovery.py game --ctrl mpc_old,mpc_new --scenarios ring_beta-10,ring_beta+15,straight_beta10 --seeds 1 --keep-trace`. 라이브 루프는 drive.py와 같습니다(AcRosEnv, `RosSession`, `prepare_drivers`, `after_send`, ControlThreads, LoopGC). 지표는 GT 관측(`/ac/vehicle/state` 등)으로 15.2와 같은 문턱을 씁니다. 결과 파일은 `bridge/recordings/bench/g2_game_recovery/results.json`(git 밖)입니다.
- 차와 모델: 게임 차는 지금 그대로(네 바퀴 구동)이고, MPC 모델은 기본 v2입니다. 뒷바퀴 구동 모델(D1)은 아직 없습니다.

| 시나리오 | 기존 MPC(`mpc_recover` 0): t_rec / 최대 β / 최대 편차 / 콘 / trim 비율 / 기록 | 새 MPC(`mpc_recover` 1) |
|---|---|---|
| ring_beta-10 | 1.50 s, 8.9°, 2.22 m, **16**, 0.16, 12.09 s | **0.47 s**, 8.9°, **0.25 m**, **0**, 0, **9.65 s** |
| ring_beta+15 | 2.32 s, 14.9°, 1.77 m, 3, 0.19, 10.83 s | 1.82 s, 14.9°, 1.42 m, 3, 0.04, 10.48 s |
| straight_beta10 | 0.87 s, 9.3°, 0.22 m, 0, 0 | 1.20 s, 9.3°, 0.24 m, 0, 0 |

- **DynEnv 벤치마크(15.4)와 방향이 같습니다.**
  - 앞 자세(β −10°): 기존은 콘 16에 편차 2.22 m입니다(DynEnv에서 콘 18, 편차 2.57 m). 새 MPC는 콘 0, 편차 0.25 m이고, t_rec는 기존의 약 1/3입니다(DynEnv 0.57 s 대 1.67 s). 새 MPC는 끝까지 혼자 몰았습니다(trim 0 %). 기존은 슬랙 폴백으로 16 %를 trim에 넘겼습니다.
  - 꼬리 자세(β +15°): 새 MPC의 회복이 22 % 빠르고 편차가 20 % 작습니다. 콘은 같습니다(DynEnv에서도 같았음). 기존 MPC는 STATUS_SLIDE(풀이 생략)가 11프레임 있었고, 새 MPC는 없었습니다.
  - 직선(β 10°): 둘 다 편차 0.24 m 안, 콘 0입니다. 새 MPC가 0.33 s 늦게 회복합니다. DynEnv에서도 새 MPC가 0.32 s 늦었습니다(1.12 s 대 0.80 s).
- 조건마다 1회라 크기는 참고용입니다. 방향(앞 자세의 콘·편차, 꼬리 자세의 폴백)은 DynEnv의 seed 3개와 같습니다.
- 풀이 시간(교란 창 p99): 기존 13–14 ms(링), 새 MPC 2.4–9.5 ms. 명령 간격 p99는 21–23 ms이고 최대 94 ms로, lease의 절반을 넘은 적은 없습니다.
- 첫 시도 한 번(ring_beta-10, 기존)은 출발 전 한 번의 344 ms 명령 공백으로 lease TIMEOUT이 나서 재시도했습니다. GC는 아니었습니다(그 프레임의 act는 7.8 ms). 슬롯 끝에 acados `ACADOS_NAN_DETECTED`가 두 줄 찍혔는데, 기존 MPC의 β +15° 회차에서 STATUS_SLIDE·status 폴백이 난 것과 같은 때로 보입니다.

### 15.10 R3: 결정적 벤치마크와 앞 미끄러짐 회복 (`mpc_abs`, 앞 슬립 띠, 언더스티어 → trim)

**결정적 벤치마크.** 같은 seed가 부하에 따라 다른 결과를 낸 원인은 두 가지였습니다.
- 풀이 메모리: `qp_solver_warm_start` 1이라 HPIPM은 직전 QP 해에서 시작합니다. 풀의 작업자 프로세스는 풀이기를 공유하므로(`shared_solver`), 한 회차의 결과가 그 작업자가 앞서 돈 회차에 따라 달라졌습니다. 어느 작업이 어느 작업자에 가는지는 부하가 정합니다. 확인: 한 프로세스에서 `ring_throttle`을 다른 시나리오 앞·뒤로 돌리면 실시간 모드에서는 GT 궤적이 달랐습니다(최대 편차 2.09 → 2.15 → 2.07 m).
- 벽시계: 시간 예산 판정(`mpc_budget_ms` × 반복 수, acados time_tot)과 감시 스레드의 기한(`mpc_deadline_s`)은 부하가 높으면 폴백·재시작을 냅니다.
- `mpc_sim_timing` 1(벤치마크 기본, `recovery.py run`; `--realtime`이면 이전처럼 벽시계): 풀이를 호출 스레드에서 하고, 예산·기한 판정은 풀이가 한 일로 계산한 지연(SQP 반복당 + QP 반복당 고정 비용, 이 PC에서 부하 없이 잰 time_tot의 최소제곱)을 읽습니다. 기한을 넘으면 늦게 돌아온 hang으로 봅니다(결과 버림, 다음 프레임에 그림자 재시작). 드라이버 reset마다 풀이 메모리를 초기화합니다. 기록되는 `solve_ms`는 그대로 벽시계 시간입니다.
- 게임·실차 경로(기본 0, `recovery.py game`, drive.py, realcar_bringup)는 바뀌지 않습니다.
- 증명(v2, 부하 상태): `ring_throttle`·`ring_beta-10`·`ring_beta+15`·`skid_overspeed` × 기존/새 MPC × seed 3개 = 24회차를 작업자 4개 풀에서 3번, 매번 작업 순서를 섞어 돌렸습니다(G2 작업과 동시). 24/24 회차의 GT 궤적 해시가 3번 모두 같았습니다. `test_recovery::test_benchmark_deterministic`가 같은 것을 확인합니다(새 작업자와 다른 시나리오를 먼저 돈 작업자에서 GT 궤적이 완전히 같음).
- R4 추가(세 번째 원인, BLAS 스레드 수): 전체 시험에서 `test_ring_throttle_no_regression`가 한 번 실패했습니다(합성 차 콘: 새 3 > 기존 2). numpy의 BLAS(MKL)는 스레드 수에 따라 결과의 마지막 비트가 달라지고, 이 미끄러짐은 그 차이를 키웁니다. 스레드 수는 프로세스마다 다릅니다: `lidar_deskew`·`perception_node`는 import될 때 `OMP/MKL/OPENBLAS_NUM_THREADS=1`을 넣고, 전체 시험의 pytest 프로세스는 그 환경을 풀 작업자에게 물려줍니다. 단독 실행은 MKL 기본값(이 PC 8개)이고, 프로세스가 볼 수 있는 코어 수(affinity)로도 바뀝니다. 같은 회차(`ring_throttle` 기존 MPC seed 1)가 8스레드에서는 콘 1개로 회복, 1스레드에서는 HPIPM이 돌아오지 않아(5 s 감시) 예비 풀이기로 바꾼 뒤 DNF였습니다.
- 수정: `recovery.run_one`이 시뮬레이션 시간 모드에서 MKL을 스레드 1개로 고정합니다(`blas_one_thread`, 런타임 `MKL_Set_Num_Threads`; CBWR 분기는 numpy가 MKL을 불러온 뒤에는 바꿀 수 없음). 감시 스레드가 진짜 hang을 잡은 뒤 예비 풀이기로 바꿀 때는 그 로딩이 끝날 때까지 기다립니다(로딩 스레드가 부하에 따라 늦어도 같은 결과). `--realtime`·게임·실차 경로는 그대로입니다.
- 증명: 합성 차 `ring_throttle` 기존/새 × seed 0–2 = 6회차를 작업자 4개 풀에서 10번(매번 새 풀, 작업 순서 섞음, 짝수 번은 기본 환경, 홀수 번은 1스레드 환경), 코어 0–7에 작업자와 부하 프로세스 4개(보통 우선순위, 70 % 간헐 부하)를 묶어 돌렸습니다. 고치기 전(4번): 6/6 회차가 환경에 따라 두 해시로 갈렸고(같은 환경끼리는 부하에서도 같음), 첫 차이는 t = 1.83 s(출발, 주입 전)의 1e-23이 주입 뒤 t ≈ 12 s에 1 mm를 넘었습니다. 고친 뒤(10번): 6/6 회차의 GT 궤적 해시가 10번 모두 같고, 부하 없는 단일 프로세스 실행과도 같습니다. `test_benchmark_deterministic`은 이제 한 작업자에 1스레드 환경을 주고 다른 작업자에는 주지 않습니다(고치기 전 코드에서는 이 둘의 궤적이 다름).
- 시험의 풀이 기한: `test_recovery`는 100 ms를 벽시계 풀이 시간(`solve_ms_max`)이 아니라 벤치마크가 판정에 쓰는 시뮬레이션 지연(`solve_ms_sim_max`)에 겁니다. 대신 놓친 기한이 하나도 없어야 합니다(`hangs` 0: 시뮬레이션 기한 초과와 돌아오지 않은 호출 모두). 부하 상태에서 벽시계로 168.7 ms(K2 실행의 `test_oversteer_attitude`)가 나온 것은 이 회차의 성질이 아닙니다. 벽시계 기한은 R3대로 `test_mpc` 오벌 시험이 감시 기한에 대해 봅니다. `solve_ms_*`는 결과에 계속 기록됩니다.
- 고정 후 값: 15.10 표의 R3 값은 8스레드에서 잰 것입니다. 1스레드에서 합성 차 `ring_throttle`은 기존 MPC가 seed 1에서 DNF(회복 2/3, 콘 2), 새 MPC는 그대로(3/3, 콘 3)입니다.

**앞 미끄러짐(언더스티어) 회복.** 결정적 벤치마크로 다시 보니 `ring_throttle`(v2)의 실패 경로는 이랬습니다.
- 깔때기 동안 RTI 한 걸음은 피크를 지난 타이어를 선형화하고, 그 기울기로는 "슬립각을 줄일수록 힘이 는다"가 됩니다. 계획이 조향을 풀었고, 깔때기가 닫히는 프레임(측정 앞 슬립이 피크 아래로)에 대칭 한계로 바뀌면서 한 걸음에 계획의 앞 슬립이 반대쪽까지 갔습니다(피크에서는 힘이 슬립각에 거의 무관하므로 QP가 슬립각을 마음대로 옮김). 슬랙 폴백 뒤 tail이 그 푼 조향을 다시 냈습니다.
- trim이 넘겨받을 때는 차가 이미 바깥으로 밀려 있었고, trim의 제동(마찰원 여유가 커져 페달이 커짐)이 앞바퀴를 잠갔습니다(앞 슬립비가 −1까지). ABS가 없었습니다.

수정(모두 추정 상태와 휠속도만 씀; 문턱은 타이어 피크와 액추에이터 속도):
- (a) **앞 잠김 한계 `mpc_abs`**(실차 기본 1). 앞바퀴 중 더 잠긴 쪽의 제동 슬립비가 앞 타이어의 피크 슬립비(모델의 `kappa_pk`; 실차는 측정 슬립비 `slipmeas.py`)를 넘으면, 초과량을 피크 단위로 잰 만큼 제동을 줄입니다(피크의 2배에서 전부). 줄이는 것은 바로, 돌려주는 것은 시간 상수 0.05 s(바퀴가 다시 도는 시간)입니다. MPC·tail·trim·정지 어느 명령이든 실제로 나가는 제동에 겁니다. TC(14절)와 같은 모양입니다. 페달이 하나라 뒤 제동도 같이 줄어듭니다.
- (b) **앞 슬립 띠 `mpc_front_band` 0.9**(`mpc_recover` 1일 때). 앞이 피크를 넘으면 깔때기 대신, 계획의 앞 슬립각을 피크의 0.9배와 피크 사이에 둡니다(측정값에서 조향 속도로 내려올 수 있는 만큼부터; 그 시간 + 차체 시간 상수 동안). 앞 슬립 제약의 런타임 하한(`lh`)이라 빌드는 그대로입니다. 측정 앞 슬립이 피크 아래로 와도 계획 한계(0.9 × 피크) 아래로 내려올 때까지는 상한을 피크로 두고 슬립각 부호를 유지합니다(히스테리시스). 위의 "한 걸음에 반대쪽" 문제를 막습니다.
- (c) **앞 미끄러짐 동안 tail 없음.**
- (d) **언더스티어는 trim `mpc_front_trim` 1**(`mpc_recover` 1일 때). 앞 미끄러짐 상태에서 두 축 슬립각이 선회 쪽으로 같은 부호이고 앞이 뒤보다 자기 피크에 대해 더 포화이면 풀이를 하지 않고(STATUS_SLIDE) trim이 몹니다. 카운터스티어(앞 슬립 부호가 반대)와 오버스티어는 MPC가 계속 몹니다. 피크를 지난 타이어는 모델에서 가장 덜 맞는 영역이고, v2에서는 (b)만으로는 계획이 차의 앞 슬립 변화를 따라가지 못했습니다. trim은 경로 조향을 유지하고 속도를 줄이며, (a)가 그 제동이 앞을 잠그지 않게 합니다. R2의 같은 시도(15.8 마지막 행)는 ABS 없이, 히스테리시스 없이, 오버스티어의 카운터스티어까지 trim에 넘겼습니다.

**결과**(결정적 벤치마크, seed 3개, 두 차: 적합 차 v2와 시험용 합성 차). 값은 기존 MPC 대비입니다. 회복 n/3, 콘·DNF는 seed 3개의 합입니다.

| 시나리오 | v2: 새 MPC(`mpc_recover` 1 + `mpc_abs` 1) vs 기존 | 합성 차: 새 vs 기존 |
|---|---|---|
| ring_throttle | 회복 2/3 = 2/3, t_rec −0.5 %, 편차 −2 %, 콘 5 = 5 (R1의 새 MPC: 1/3, 편차 +65 %, 콘 6) | 3/3 = 3/3, t_rec −7 %, 편차 −4 %, 콘 3 = 3 |
| ring_beta+15 | 2/3 → 3/3, t_rec −25 %, 편차 −19 %, 콘 6 → 4, trim 비율 0.18 → 0 | 0/3(DNF 3) → 3/3(DNF 0) |
| ring_beta+10 | t_rec −18 %, 편차 −6 %, 콘 같음 | t_rec −41 %, 편차 −56 %, 콘 6 → 4 |
| ring_beta+5 | 같음 | t_rec +0.5 s, 편차 −9 %, 콘 0 = 0 |
| ring_beta-5 | t_rec −55 %, 편차 −86 %, 콘 44 → 0 | 0/3(콘 22) → 3/3(콘 0) |
| ring_beta-10 | 2/3(스핀 1, DNF 3) → 3/3(DNF 0), 편차 −84 %, 콘 18 → 0 | 0/3(DNF 3) → 3/3(DNF 0) |
| ring_yawkick | t_rec +5 %, 편차 −18 % | t_rec +12 %, 편차 −34 % |
| ring_patch80 | 같음 | 회복 2/3 → 3/3 |
| ring_patch60 | 둘 다 3회 모두 스핀·DNF, 편차 −35 %, 콘 5 → 6 | 둘 다 3회 모두 DNF, 편차 −43 % |
| skid_overspeed | 같음 | t_rec −5 % |
| straight_beta5 | t_rec −75 % | t_rec +0.33 s, 편차 같음 |
| straight_beta10 | t_rec +38 %, 편차·콘 같음(15.4와 같은 차이) | t_rec +31 %, 편차·콘 같음 |
| straight_beta15 | t_rec −7 % | t_rec −26 % |
| 정상 Skidpad / Accel | 기록·콘 차이 0 | 기록·콘 차이 0 |

- 합성 차의 `ring_beta+5`·`straight_beta5`의 t_rec 증가는 R1의 깔때기에서 옵니다(이 절의 (b)(d)를 끄고 `mpc_abs`만 켜도 같은 값). `straight_beta10`과 같은 종류(편차·콘 같음)입니다.
- ABS 단독(기존 MPC + `mpc_abs`)은 v2에서는 고르게 같거나 좋았지만(β +15° 회복 2/3 → 3/3), 합성 차 `ring_beta-5`에서 DNF 0 → 2였습니다. 그래서 `mpc_abs`는 `mpc_recover`와 함께 켭니다(기본값 0, 실차 설정 1).
- 풀이 시간(acados time_tot, 벽시계, 4 worker + 다른 작업): 새 MPC 회차별 p99 중앙값 v2 4.9 ms / 합성 3.4 ms, 회차별 p99 최대 15.4 / 8.9 ms, 교란 창 p99 최대 21.8 / 11.3 ms. 한 번의 최대값 112.8 ms(v2 `straight_beta10`, 시뮬레이션 시간에서는 정상)는 기계 부하로, 실시간 경로라면 기한(0.05 s) 초과 한 번입니다.
- 시뮬레이션 시간 모드에서 합성 차 `ring_beta-5`의 기존 MPC가 HPIPM 안에서 돌아오지 않은 적이 한 번 있었습니다. 그래서 이 모드에도 감시 스레드를 남기되, 기한을 모든 정상 풀이보다 훨씬 긴 5 s로 둡니다(진짜로 멈춘 호출만 잡음; 그 뒤 예비 풀이기로 바꾸는 것은 결정적이지 않음).

**기본값.** `spec_stack.mpc_params`(실차, realcar_bringup이 씀)에 `mpc_recover` 1, `mpc_abs` 1. 드라이버 기본값(게임 벤치, drive.py 기본)은 그대로 0입니다.

**게임 확인**(2026-12-05 00:58–01:10, ACL Proving Ground All, 게임 차 그대로, 각 1회).
- 실차 스택 Skidpad 미션(`realcar_bringup.py --game ... --mission skidpad`, `spec_stack.mpc_params` = 새 기본값)과 judge: 판정 PASS(AS 순서, 정지 영역 안), KSAE 기록(R2 + L2 + 콘당 0.125 s) 콘 0, MPC가 100 % 몲, hang 0, 명령 간격이 lease의 절반을 넘은 적 없음. judge와 드라이버의 기록이 같습니다.
- `recovery.py game --ctrl mpc_new`(15.9와 같은 킥): `ring_beta-10`은 15.9의 새 MPC 대비 t_rec −66 %, 편차 −20 %, 콘 0 = 0. `ring_beta+15`는 t_rec +8 %, 편차 +1 %, 콘 3 = 3이고, 언더스티어 판정으로 9프레임을 trim이 몰았습니다(trim 비율 0.04 → 0.11). 1회씩이라 크기는 참고용입니다.

**시험.** `test_recovery`: `ring_throttle`을 두 차(v2 모델 파일이 있을 때)에서 seed 3개로 돌려 새 MPC가 기존보다 회복 수·콘·DNF가 나쁘지 않고 최대 편차가 5 cm 안인지, 그리고 결정성. `test_mpc`의 오벌 주행은 시뮬레이션 시간으로 폴백 비율을 보고, 벽시계 풀이 시간이 기한 안인지는 따로 봅니다.

**남은 것.** 앞·뒤 제동 배분을 따로 낼 수 없으므로(페달 하나) "뒤 쪽 제동으로 감속"은 하지 않았습니다. 언더스티어를 trim에 넘기는 판정(앞만 피크를 넘어 시작, 선회 쪽 슬립, 요레이트 부족)은 두 차에서 맞았지만, 실차의 앞 슬립각은 추정값이라 그 잡음에서 판정이 흔들리는지는 실차 기록으로 봐야 합니다.

### 15.11 추정 상태에서의 미끄러짐 판정 (`Obs.vy_sd`, `FUNNEL_Z`)

실차 스택의 상태는 추정이고, vy 오차는 슬립각에 그대로 들어갑니다(α = δ − atan((vy + l·r)/vx), σα = σvy / vx; yaw rate는 자이로라 레버암에서의 잡음이 훨씬 작음).
- 위치추정 노드(docs/07 §8)는 twist 공분산에 vy 분산을 냅니다. `ros_env`가 그것을 `Obs.vy_sd`로 넘깁니다(GT odom은 0이라 None).
- 깔때기(15.3), 앞 미끄러짐의 tail 금지와 히스테리시스(15.10 (b)(c)), 언더스티어 → trim(15.10 (d))은 측정 슬립각에서 `FUNNEL_Z`(2) × σα를 뺀 값으로 판정합니다. 한계를 한쪽 2σ(97.7 %) 넘어야 미끄러짐입니다. 앞 슬립 띠의 시작점(측정 앞 슬립)은 그대로입니다.
- σ가 없는 상태(GT, 벤치마크의 `est=st`)에서는 이전과 같습니다. 회복 벤치마크(결정적, `mpc_new`, seed 3개)는 적합 차와 합성 차 모두 44/44 회차가 고치기 전과 결과가 같습니다(상태, t_rec, 최대 편차, 콘, 스핀, 기록, 최대 β·슬립비, 몬 비율).
- 크기: Skidpad 11–12 m/s에서 EKF의 vy σ는 0.09–0.10 m/s, 그래서 2σα ≈ 1°입니다. 실제 vy 오차 RMS는 mock 0.035–0.042 m/s(σ가 보수적), 게임 0.08–0.09 m/s(σ와 맞음)입니다.
- 결과: 추정 상태 Skidpad에서 깔때기·trim·폴백 프레임은 고치기 전에도 mock과 게임 모두 0이었습니다. 이번 속도 손실의 원인이 아니었고(docs/07 §8.6), 실차 추정 σ가 커질 때 거짓 판정을 막는 장치입니다. 게임 추정 상태 Skidpad의 앞 슬립각 p95는 6.9–7.0°로 GT 상태(6.9°)와 같았습니다.

## 16. 특권 증류 1단계 (교사 → 학생, `apps/laplab/policy/distill.py`)

15.6의 계획을 실행한 첫 단계입니다. 실차로 옮겨 가는 것은 게임 값이 아니라 구조와 절차입니다: 정책 계약(docs/09, v4), 특권 교사 흉내(BC + DART, DAgger), ONNX 내보내기, 안전 게이트 아래 주행, 섀도 모드. 수치는 모두 상대값입니다.

### 16.1 교사와 헤드룸 (먼저 확인)

- **교사**(`recovery.py`의 `teacher`): 실차 MPC(`mpc_new` = `spec_stack.mpc_params`와 같은 `mpc_recover` 1, `mpc_abs` 1, 그립 사후분포 k 1.5)에 플랜트의 참 그립(노면 × 패치)을 매 프레임 줍니다(`MpcDriver.mu_truth`, DynEnv 전용 훅). 사후분포는 쓰지 않습니다. 이 벤치마크는 센서 잡음이 없어 추정기 입력이 이미 참 상태(vy, yaw rate, 슬립비)이므로, 두 MPC의 차이는 그립을 아느냐뿐입니다. 추정기 없이 GT 관측을 그대로 쓰는 `teacher_gt`도 v2에서 돌렸고 `teacher`와 거의 같았습니다(추정기는 액추에이터 지연만 예측).
- 결정적 벤치마크(`mpc_sim_timing` 1), seed 3개, 두 차. 값은 교사 대비 실차 MPC(`mpc_new`)입니다.

| 시나리오 | v2: 교사 vs 실차 MPC | 합성 차: 교사 vs 실차 MPC |
|---|---|---|
| ring_patch60 | DNF·스핀 3 → 0, 최대 편차 −21 %, 콘 6 → 9 | DNF 3 → 0, 편차 −23 %, 콘 5 → 9 |
| ring_patch80 | 회복 0/3 → 3/3, 편차 −41 %, 콘 6 → 0 | 회복 3/3 = 3/3, 콘 6 → 2, t_rec +43 % |
| skid_overspeed | t_rec −35 %, 편차 +87 %, 콘 0 = 0 | t_rec −32 %, 콘 0 → 2 |
| Accel 명목 (75 m 비용) | **−13 %** | **−12 %** |
| Skidpad 명목 (기록) | +0.03 % | −0.04 % |
| ring_beta±5/10/15, yawkick, throttle, straight_beta | 같거나 조금 나쁨(예: ring_beta-10 t_rec 0.57 → 1.22 s, straight_beta5 0.07 → 0.77 s) | 같거나 조금 나쁨 |

- **헤드룸은 있습니다. 다만 그립이 바뀌는 곳에만 있습니다.** 노면 패치(×0.6에서 DNF가 없어짐, ×0.8에서 콘이 없어짐)와 Accel 출발입니다. 자세 교란(β, yaw kick, 스로틀)에서는 실차 MPC가 이미 교사만큼 회복합니다. 이 MPC의 회복(15절)은 추정 상태만으로 되고, 그립을 안다고 더 나아지지 않습니다.
- Accel −13 %는 그립 사후분포의 출발값(평균 1 − k·σ₀ = 0.7)에서 옵니다. 실차는 이 몫을 그립 저장소(13.11, 벤치마크에서는 끔)로 메웁니다. 학생이 이 몫을 배우면 그립을 모르는 채로 1을 가정하는 셈이라 위험합니다. 그래서 학습 데이터의 노면 그립을 ×0.85–1.1로 무작위화했고, 학생이 그 차이를 휠 슬립으로 알아채야 합니다.

### 16.2 데이터와 DAgger

- 수집기 `policy/distill.py collect`: 에피소드마다 차(v2, 합성), 교란 종류(없음, ring β, straight β, yaw kick, 노면 패치, 과속, 스로틀), 출발 조건(명목, 국소화 오차 저/중), 도메인 무작위화(노면 그립 ×0.85–1.1, 질량 ×0.95–1.05)와 센서 잡음(`NoisyEnv`)을 뽑습니다. 교사는 매 프레임 실행하고(`ImitationDriver(sync="exec")`), DART 잡음을 조향에 더해 교사가 스스로 벗어난 상태에서 되돌아오는 시연을 남깁니다. 작업자 4개 이하, 낮은 우선순위. 에피소드 하나라도 터지면 수집은 실패 코드로 끝납니다.
- 라벨은 늘 교사 명령, 관측은 학생 계약(실차 신호만)입니다. 교사의 특권(참 그립)은 라벨에만 들어가고 관측에는 들어가지 않습니다.

| 라운드 | 운전 | 에피소드 | DNF | 프레임 (BC 대비) |
|---|---|---|---|---|
| BC | 교사 + DART | 48 | 0 | 1 |
| DAgger 1 | 학생 it0와 교사를 반씩(β 0.5) | 24 | 8 | 약 0.5 |
| DAgger 2 | 학생 it1만(β 0) | 24 | 1 (patch) | 약 0.5 |

- DAgger 1의 DNF 8은 it0 학생이 교란에서 벗어난 결과이며, 바로 그 상태들이 라벨을 받아 it1의 데이터가 됩니다. DAgger 2에서는 학생 혼자 몰아도 23/24가 완주했습니다.

### 16.3 계약과 네트워크

- 계약 v4(docs/09 13절): v3에 네 바퀴 슬립비와 차체 이력(vy, r, ax, ay의 지연 6/12/24 프레임)을 더했습니다. 그립을 직접 못 보는 학생이 그립 변화를 알아챌 신호는 슬립비와 "명령 대비 차체 반응"의 이력뿐이기 때문입니다. 슬립비는 실차 휠 속도 센서와 추정 속도로 만들 수 있는 신호입니다.
- 출력은 잔차가 아닌 **직접 액추에이터 명령**(조향, 종방향)이며 게이트 아래에서만 씁니다. 표준 방식이고, 게이트가 MPC 명령과 비교해 거부·인계하는 구조와 그대로 맞습니다. 잔차는 MPC가 실패하는 곳(패치 DNF)에서 기준 자체가 틀려 이득이 작습니다.
- MLP 2×256(ELU, tanh 출력), 이력 입력에 학습 잡음, 세 번 학습(it0, it1, it2). ONNX 내보내기 후 PyTorch와의 차이는 1e-6 수준, 추론 p99는 1 ms 미만(2 ms 예산 안).

### 16.4 평가 (DynEnv, 결정적, seed 0, 학생 = it2 + 게이트)

값은 실차 MPC(`mpc_new`) 대비 상대값, 괄호는 교사 대비입니다. 콘 수는 절대값입니다.

| 시나리오 | v2 학생 | 합성 차 학생 |
|---|---|---|
| Skidpad 명목 (KSAE 기록) | 콘 0, +2.1 % (교사 대비 +2.0 %) | 콘 0, +2.9 % (교사 대비 +3.0 %) |
| Accel 명목 (75 m 비용) | −11 % (교사 대비 +3 %) | −10 % (교사 대비 +3 %) |
| ring_beta−10 | t_rec −17 %, 편차 −36 % | t_rec −58 %, 편차 −34 % |
| ring_beta−5 / +5 | t_rec −4 % / +49 % | t_rec 약 11배 / +33 % |
| ring_beta+10 | t_rec +115 % | 회복 판정 없음(편차 −9 %) |
| ring_beta+15 | t_rec +9 %, 콘 1 → 2 | t_rec +5 %, 콘 1 → 2 |
| yaw kick | t_rec +10 % | 같음 |
| skid_overspeed | t_rec −30 %, 콘 0 | t_rec +51 %, 콘 0 |
| ring_patch80 | 회복 없음, 콘 2 (MPC와 같음, 교사는 콘 0) | 회복 없음, 콘 1 (MPC는 회복, 콘 2) |
| ring_patch60 | DNF (MPC와 같음, 교사는 완주) | DNF (MPC와 같음) |
| straight_beta15 | 콘 1, 비용 +22 % | 콘 0, 비용 −9 % |

- 두 차 모두 17개 중 16개 완주, 남은 하나는 MPC도 DNF인 patch60입니다. 명목 Skidpad는 콘 0, 실차 MPC보다 2–3 % 느립니다. Accel은 교사의 이득 대부분(교사 −13 % 중 −11 %)을 가져왔습니다.
- 교사의 진짜 이득(패치)은 **게이트 때문에 가져오지 못했습니다.** patch60의 교란 창에서 학생 몫은 0.02이고, 게이트 없이 학생만 몬 진단 런(`student_raw`)에서는 합성 차 patch80을 회복(콘 0)했습니다. 게이트의 "MPC 기준과 가까움" 검사가 학생이 교사를 따라 MPC와 달라지는 바로 그 순간에 거부합니다. 2단계의 첫 과제입니다.
- 게이트 없는 학생은 v2 Accel에서 스핀 판정, 과속 Skidpad에서 콘 2를 냈습니다. 학생을 게이트 없이 주 운전자로 쓰지 않는 근거입니다.

### 16.5 게이트 통계

| | v2 | 합성 차 |
|---|---|---|
| 학생이 실제로 몬 프레임 비율 | 0.73 | 0.78 |
| 거부(trip) / 100 프레임 | 0.32 | 0.20 |
| 교란 창(5 s) 학생 몫 | 0.02 (patch60) – 1.0 | 0.02 (patch60) – 1.0 |
| 주된 거부 사유 | 조향 차이, 콘 예측, 가끔 앞바퀴 슬립 | 같음, 가끔 뒷바퀴 슬립 |

- 직선 출발 구간은 학생 몫이 0.5–0.65로 낮습니다. 출발 직후 종방향 차이로 MPC에 넘긴 뒤 다시 받기까지의 유지 시간 때문입니다.

### 16.6 게임 섀도

- 게임 플랫폼, KSAE Skidpad 1회, 실차 MPC 파라미터가 운전하고 학생(v4 ONNX)은 같은 관측으로 계산만 하며 두 명령을 프레임 로그에 나란히 남겼습니다. MPC는 콘 0으로 완주했습니다.
- 조향 차이는 99.3 %의 프레임에서 게이트 문턱(0.15) 안이고, 학생 계산 시간 p99는 1 ms 미만입니다. 같은 설정의 DynEnv 대비 조향 RMSE 비는 1.8배로, 게임 간극 기준(1.5배)을 넘습니다. 학습 데이터에 게임 잡음 특성이 없기 때문이며, 게임 기록에 맞추지 않고 2단계의 잡음·지연 무작위화로 다룹니다.
- `realcar_bringup.py --shadow`도 판정은 통과(AS 순서, 콘 0)했지만 섀도 비교는 무효였습니다. `drive.py`가 섀도에 미션의 GT 코스(원점 기준)를 주고, 주 운전자는 코스 노드가 다시 맞춘 게임 좌표 코스로 달리기 때문입니다. 실차 플랫폼에서 섀도는 주 운전자와 같은 코스를 받아야 합니다(미해결).

### 16.7 테스트

`tests/python/test_distill.py`(slow): 게이트 아래 ONNX 학생이 두 차에서 명목 Skidpad를 콘 0으로 끝내고, ring β−10에서 스핀 없이 회복하며 벤치마크 문턱(편차) 안에 머무는지, 그 동안 학생이 실제로 과반을 몰았는지 확인합니다. 추론 p99 < 2 ms도 확인합니다. 모델이 없으면 건너뜁니다. 학습은 테스트에 넣지 않습니다.

### 16.8 2단계 제안

1. 게이트 기준: "MPC와 가까움" 대신 예측 안전 검사(코리도, 콘, 슬립의 단기 예측)만으로 거부하는 모드를 실험해 패치 이득을 살리는지 봅니다. 기준 검사는 섀도 단계에서만 씁니다.
2. 데이터: 그립 변화 시나리오(패치 폭·깊이, 젖은 노면 전환)를 늘리고, 센서 잡음·지연·액추에이터 지연을 무작위화합니다. 검증 세트를 시나리오 단위로 따로 둡니다.
3. DAgger를 2회 더(β 0), 이후 교사 가치를 보상으로 한 RL 미세조정(잔차 정책 또는 행동 제약 RL).
4. 실차 데이터가 생기면 같은 계약으로 섀도 로그를 모아 오프라인 평가부터 합니다.
