# 무인 실험 (야간 System Identification 런)

밤새 사람 없이 같은 기동을 반복해 차량 동역학 식별용 데이터를 쌓는 기능입니다.

구성 요소는 네 가지입니다.

| 구성 | 역할 |
| --- | --- |
| Sim-command 채널 (`Local\AC_Autonomy_SimCmd`) | ROS에서 차량을 순간이동/트랙 복귀/세션 재시작시킵니다. Lua 쪽은 모든 호출을 `pcall`로 감싸고, 시작 시 사용 가능한 CSP API를 탐지(capability probe)해 알려 줍니다. |
| `experiment_runner` (`ros2/src/ac_experiments`) | JSON 계획을 읽어 런마다 RESET → ARM → PREP → EXCITE → RECOVER → DISARM을 수행하고, 결과를 `runs.jsonl`에 남깁니다. |
| `apps/supervisor/supervisor.py` | relay·runner·MCAP 녹화기(·foxglove_bridge)를 띄우고 감시·재시작합니다. 게임 생존/멈춤을 감시하고 Windows 절전을 막으며, 아침 보고서 `REPORT.md`를 씁니다. |
| `experiments/plans/*.json` | 실험 계획 (실험 영역, 시작 자세, 경로, 기동 목록, 한계값) |

> **사람 개입 원칙:**
> - 기존 이양/패닉 의미는 그대로입니다. 브레이크·조향 개입과 F11 패닉은 epoch 단위로 래치되고, 사람이 개입하면 **계획 전체가 일시정지**합니다. 이때 복구 명령도, 리셋도 보내지 않습니다.
> - 자동으로 다시 시작하지 않습니다. 사람이 `pixi run exp-resume`를 실행해야 이어집니다.

## 1. 빠른 실행

### 모의(mock) 실행 (게임 불필요)

```powershell
pixi run build
pixi run night-mock                     # 작은 계획(2기동)을 mock_ac로 실행
pixi run night -- --mock --plan experiments/plans/fsk_skidpad_lateral.json --max-hours 0.5
```

- mock 모드는 **별도 공유메모리 이름**(`AC_AUTONOMY_SHM_NAMESPACE=supervisor_mock`)과 **별도 ROS 도메인**(43이면 44로 바꿈)을 씁니다.
- 그래서 게임이 켜져 있어도 게임 속 차량을 건드리지 않습니다.
- 결과는 `bridge/recordings/experiments/<세션>/`에 저장됩니다.

### 실제 게임 실행

1. 아래 2장의 PC 점검을 마칩니다.
2. AC를 실행하고, 계획의 트랙(`track_id`)과 차량(`car_id`)으로 Practice 세션에 들어갑니다.
   - CSP Lua 앱 `AC Autonomy Bridge`가 켜져 있어야 합니다.
   - 앱 창의 `SimCmd:` 줄에서 sim-command 채널이 살아 있는지 확인합니다. 실제 게임에서 쓸 수 있는 리셋은 teleport뿐입니다 (5장 참고).
3. 다른 relay(런처 포함)와 `baseline_driver`를 종료합니다. 수퍼바이저는 이들이 켜져 있으면 시작을 거부합니다.
4. 실행합니다.

   ```powershell
   pixi run night -- --plan experiments/plans/fsk_skidpad_lateral.json --max-hours 8
   # 게임이 죽었을 때 자동 재시작까지 원하면 (Content Manager 바로가기 등, 직접 만든 명령)
   pixi run night -- --plan ... --ac-restart-cmd "C:\path\to\start_ac_skidpad.bat"
   ```

5. 아침에 `bridge/recordings/experiments/<세션>/REPORT.md`를 엽니다.

### 실행 중 제어

```powershell
pixi run exp-pause    # 현재 런을 안전하게 끝낸 뒤 일시정지
pixi run exp-resume   # 재개 (사람 개입·리셋 실패로 멈춘 경우도 이것으로 재개)
pixi run exp-stop     # 현재 런을 안전 정지한 뒤 종료
```

수퍼바이저 콘솔에서 Ctrl+C를 누르면 다음 순서로 정리합니다.

1. runner를 안전 정지합니다 (감속·정차·disarm).
2. 녹화기를 정상 종료합니다 (MCAP 마무리).
3. relay를 종료합니다.

같은 `--session` 이름으로 다시 실행하면 `runs.jsonl`의 이력을 읽어 이어서 진행합니다.

## 2. 야간 실행 전 PC 점검

- **Windows Update:**
  - 사용 시간(Active hours)을 실험 시간대로 설정합니다. 또는 업데이트를 일시 중지합니다.
  - 자동 재부팅이 가장 흔한 중단 원인입니다.
- **Steam 자동 업데이트:**
  - AC의 업데이트 설정을 "실행할 때만 업데이트"로 바꿉니다.
  - Steam 다운로드 제한 시간대도 설정합니다.
  - 실험 중 Steam이 AC를 업데이트하면 게임이 종료됩니다.
- **CSP FPS 제한:**
  - 게임 FPS를 모니터 주사율 이하의 고정값(예: 60~100)으로 제한합니다.
  - 물리 333 Hz는 FPS와 무관하지만, 상태 프레임 주기가 FPS를 따라가므로 일정한 편이 좋습니다.
  - 창이 비활성일 때 FPS를 줄이는 옵션은 끕니다.
- **전원:** 절전·화면 꺼짐·디스크 절전을 확인합니다.
  - 수퍼바이저가 `SetThreadExecutionState`로 절전을 막지만, 노트북이면 전원 연결과 덮개 닫힘 동작도 확인합니다.
- **알림·팝업:** Discord·Steam 오버레이, 백신 검사 일정이 포커스를 빼앗지 않게 합니다.
- **AC 설정:**
  - 차량 손상(damage)을 0%로 둡니다. 연속 리셋 실험에서 손상이 누적되지 않게 합니다.
  - 타이어 마모와 연료 소모 배수는 실험 목적에 맞게 정합니다. 리셋할 때 `fuel_mult`로 연료를 채웁니다.
- **디스크 공간:** MCAP은 `zstd_fast` 프리셋(청크 zstd 압축)으로 녹화하며, 상태 토픽만으로 시간당 수백 MB 수준입니다.
  - 카메라·LiDAR는 녹화하지 않습니다. 필요하면 `RECORD_TOPICS`를 바꿉니다.

## 3. 런 상태 기계

```text
WAIT_STATE → [RESET] → ARM → PREP → EXCITE → RECOVER → DISARM → 결과 기록 → 다음 런
               │                                    ▲
               └─ teleport → reset_to_track → restart_session (실패 시 다음 방법으로)
```

### RESET

- 방법을 순서대로 시도합니다.
  - `NOT_AVAILABLE`(API 없음, 허용 안 됨)인 방법은 세션 동안 끕니다.
  - 연속 실패가 `max_consecutive_failures`에 도달해도 끕니다.
- 명령 결과가 OK이면 다음을 확인합니다.
  1. 차가 `settle_hold_s` 동안 정지해 있어야 합니다.
  2. teleport였다면 시작 자세에서 위치·방향 허용오차 이내인지 봅니다.
  3. teleport가 아니면 경로나 트랙 중심선 가까이 있는지 봅니다.
- 모든 방법이 실패하면 계획이 `reset_failed`로 일시정지합니다. `failure_pause_s` 뒤 자동으로 재개합니다.

### ARM

새 drive epoch를 엽니다.

### PREP

- 리셋이 차를 경로 밖에 내려놓으면(트랙 복귀·세션 재시작) **TRANSFER**를 합니다.
  - 트랙 중심선을 `transfer_speed_mps`로 따라가다가 경로에 합류합니다.
  - 합류 조건: |cte| ≤ `transfer_join_cte_m`, 방향 오차 ≤ `transfer_join_heading_deg`.
- 그 뒤 기동 속도와 경로를 유지하며 안정화합니다.
- 끝에서 trim 조향·스로틀을 평균합니다.

### EXCITE

- 기동 신호를 trim 위에 더합니다.
- `feedback_fraction`이 있으면 경로 추종 피드백을 일부 섞습니다.

### RECOVER

- 브레이크로 정지시키고 바퀴를 곧게 합니다.
- 스핀이면 브레이크 `spin_recover_brake`, 조향 0으로 정지시킵니다.

### 중단 조건 (status = `aborted`, 시도 횟수에 포함)

- 실험 영역 이탈 (`safe_area_margin_m` 고려)
- 스핀: 요레이트 또는 횡슬립이 `spin_hold_s` 동안 한계를 넘을 때
- 과속
- 경로 방향 오차
- 단계 타임아웃
- EXCITE가 경로 끝 정지거리에 닿으면 중단하지 않고 `truncated`로 정상 종료합니다.
- 상태 끊김(`stale_state_s`)은 차량 탓이 아니므로 `interrupted`로 기록하고 시도 횟수에 넣지 않습니다.

### 예상 밖 disarm

| disarm 사유 | 런 결과 | 계획 동작 |
| --- | --- | --- |
| `USER_BRAKE`, `USER_STEER`, `PANIC_F11` (사람 개입) | `takeover` | **계획 일시정지** (`takeover:<사유>`). 복구 명령도 리셋도 하지 않습니다. 재개는 사람만 합니다. |
| `PAUSED` (게임 일시정지) | `interrupted` | 게임 재개를 기다린 뒤 다음 런을 진행합니다. |
| `REPLAY`, `HOST` | `interrupted` | 계획 일시정지 |
| `TIMEOUT`, `SIM_COMMAND` | `interrupted` | 다음 런 진행 |
| 다른 소유자의 새 epoch | `interrupted` | 계획 일시정지 (`foreign_arm`) |

### 시도 횟수와 실패 처리

- `ok`와 `aborted`만 시도로 셉니다.
- `max_attempts_per_run`을 넘으면 그 런은 `gave_up`으로 넘어갑니다.
- 연속 10번 `ok`가 아니면 계획이 `too_many_failures`로 일시정지합니다. `failure_pause_s` 뒤 자동으로 재개합니다.

### 수퍼바이저의 게임 감시

상태 공유메모리를 읽기 전용으로 엽니다. `producer_pid`가 살아 있는지와 `frame_index`가 증가하는지를 봅니다.

**게임이 죽거나 멈추면 (`--ac-hang-timeout-s`, 게임 일시정지 플래그일 때는 제외):**

1. 계획을 일시정지합니다.
2. `--ac-restart-cmd`가 있으면 `acs.exe`를 종료하고 그 명령을 실행합니다.
   - 새 프레임이 들어오면 재개합니다.
   - 재시작 횟수 한도는 `--max-ac-restarts`입니다.
3. 명령이 없으면 경고만 남깁니다. 경고는 `ALERT.txt`, 메시지 박스, `--alert-cmd`로 전달됩니다.
   - 같은 게임이 멈췄다가 스스로 회복하면 재개합니다.
   - 사람이 게임을 다시 켠 경우에는 `exp-resume`을 기다립니다.

**재개하지 않는 경우:** 사람 개입 등 다른 이유로 이미 멈춰 있던 계획은 자동 재개하지 않습니다.

**프로세스 재시작과 종료:**

- runner·relay·녹화기가 죽으면 지수 백오프로 재시작합니다 (시간당 `--max-restarts-per-hour`).
  - runner는 `runs.jsonl`에서 이어갑니다.
  - 게임 장애 중이거나 사람이 멈춘 상태였다면 runner를 `start_paused`로 띄웁니다.
- 수퍼바이저 자체가 죽으면 Job object가 자식 프로세스를 모두 종료합니다.
  - 그러면 Lua 쪽 200 ms 리스 워치독이 차량을 disarm합니다.

## 4. 실험 영역 (`safe_area`)

이 프로젝트는 시뮬레이터 전용이라, 실험 영역은 안전장치가 아니라 **실험 범위**입니다.

- 계획의 `safe_area`(원·다각형의 합집합)는 GT 콘과 중심선에서 계산한 값입니다.
- 차가 영역을 벗어나면 런을 중단하고(`left_safe_area`), teleport로 시작 자세에 되돌린 뒤 다음 런으로 넘어갑니다.
- 게임 안에서 사람이 미리 확인할 필요는 없습니다. 영역 밖으로 자주 나가면 결과의 `aborted` 비율로 드러나니, 그때 영역이나 기동 속도를 조정합니다.

## 5. Mock에서 검증된 것과 게임에서 확인해야 하는 것

### Mock·단위 테스트로 검증됨

- 상태 기계 전체: 리셋 폴백, TRANSFER, 사람 개입 일시정지·재개, 게임 일시정지, 실험 영역 이탈 중단과 포기, 리셋 실패 일시정지, 이력 재개 (`tests/test_experiments.cpp`, 결정론적 시뮬레이션).
- 신호 생성기: chirp 위상, multisine 주파수 격자와 피크, 최대 길이 PRBS.
- 계획 파싱과 기하 검사.
- Sim-command 공유메모리 ABI의 C++/Lua 일치 (`tests/python/test_ipc_lua_parity.py`).
- 수퍼바이저의 환경 분리, 게임 감시 판단, 보고서 생성 (`tests/python/test_supervisor.py`).
- 다음 두 테스트는 프로세스를 띄우는 e2e 테스트입니다. mock + relay + runner 2기동 계획과 수퍼바이저 smoke test로, 격리된 ROS 도메인과 공유메모리 이름을 씁니다. `pixi run test`에 포함됩니다.
  - `experiment_runner_e2e_test`
  - `supervisor_mock_smoke_test`

### 게임에서 확인됨 (2026-12-02, CSP 0.2.11, 오프라인 Practice, FSK 2026 Skidpad, ucm_2016)

- **Lua 로딩:** `sim_commands.lua`가 오류 없이 로드되고, 능력 탐지가 `/ac/sim/capabilities`로 나옵니다. 파일을 바꾸면 CSP가 앱을 자동으로 다시 불러옵니다.
- **앱 스크립트에서 쓸 수 있는 함수:** `physics.setCarPosition`, `physics.setCarVelocity`, `physics.resetCarState`, `ac.restartAssettoCorsa`(탐지만 하고 호출하지 않음).
- **앱 스크립트에 없는 함수:** `ac.resetCar`, `ac.isCarResetAllowed`, `ac.tryToRestartSession`, `ac.tryToTeleportToPits`, `physics.allowed`. 그래서 실제 게임에서는 **리셋 방법이 teleport 하나뿐**입니다. `reset_to_track`과 `restart_session` 폴백은 능력 탐지에서 빠지고 시도되지 않습니다. teleport가 계속 실패하면 러너는 `reset_failed`로 일시정지합니다.
- **teleport:** 정지한 차를 2 m 앞으로 옮겼을 때 결과 `OK`(3프레임 만에 확인). 1.5초 뒤 목표와의 오차는 0.03 m, 방향 오차 0°, 속도 0이었습니다.
  - CSP의 `physics.setCarPosition(car, pos, dir)`은 차를 `dir`의 **반대 방향**으로 놓습니다. `sim_commands.lua`는 뒤집은 벡터를 넘깁니다. 고치기 전에는 차가 180° 돌아간 채로 놓이고 몇 초간 미끄러졌습니다.
  - `/ac/sim/command_result`의 `final_position`은 `car.position`(차체 원점)이라 base_link(뒤차축)와 축 방향으로 1 m 안팎 다릅니다.
- **기어:** teleport 뒤(`physics.resetCarState`) 차는 중립입니다. CSP의 `requestedGearIndex`는 AC 내부 번호(0 = R, 1 = N, 2 = 1단)를 씁니다. 1을 보내면 중립 그대로였고 2를 보내자 1단이 들어갔습니다. 브리지 Lua는 ROS 규약(`-1` R, `0` N, `1..N`)에 1을 더해 넘깁니다. 후진(`-1`)은 아직 확인하지 않았습니다.
- **브리지 PID와 QPC:** CSP에서는 `ffi.C`의 Win32 호출이 되지 않아 `producer_pid`가 0이고 QPC 시각 정렬도 꺼져 있습니다. mock의 게임 감지는 PID 대신 프레임 갱신을 봅니다.

### 초기 속도: 속도를 준 teleport와 속도 킥 (G2, 2026-12-04)

- `ac_msgs/srv/SimCommand`에 `vx`, `vy`가 있습니다(추가만 함, 기본 0). 차체 속도를 차의 base_link 축(x 앞, y 왼쪽, m/s)으로 줍니다. `VehicleState.velocity_base_mps`와 같은 틀입니다. 방향에서 β만큼 돌린 속도 벡터가 초기 sideslip입니다.
  - `TELEPORT`: 리셋 뒤 목표 방향 기준으로 그 속도를 줍니다(처음 3프레임 다시 줌). 바퀴는 그 속도로 구르도록 돌려 둡니다(`physics.setWheelAngularVelocity`, 잠긴 바퀴로 시작하지 않게). 확인은 그 속도로 나아간 목표 위치와 속도 오차로 합니다. `vx`, `vy`가 0이면 예전과 똑같이 정지 상태입니다.
  - `SET_VELOCITY`(새 명령 5): 차가 있는 자리에서 실행 순간의 차 방향 기준으로 속도를 한 번 바꿉니다(수직 속도 유지). 위치·요레이트·바퀴 속도는 그대로이고 **주행 override를 풀지 않습니다**(주행 중 킥). 다음 프레임에 속도가 맞는지 확인합니다.
  - 요레이트는 줄 수 없습니다. CSP 0.2.11 앱 API에 차의 각속도를 정하는 함수가 없습니다(`physics.RigidBody:setAngularVelocity`는 스크립트로 만든 물체용). teleport는 리셋 때문에 요레이트가 거의 0이고, `SET_VELOCITY`는 차의 요레이트를 그대로 둡니다.
- 속도는 별도 매핑 `Local\AC_Autonomy_SimCmdExt`(`AcSimCmdExtShm`, 같은 `command_id`, 요청의 `kSimReqFlagExtension` 비트)로 갑니다. `AcSimCmdShm`의 배치와 ABI는 그대로라 예전 relay와 새 앱, 새 relay와 예전 앱이 섞여도 됩니다.
  - 새 앱은 능력 비트 `request_extension`(`/ac/sim/capabilities`)을 냅니다. 이 비트가 없는 앱(속도를 모르는 앱)에는 relay가 속도 요청을 거절합니다. 속도 없는 teleport는 그대로 보냅니다.
  - 예전 relay는 확장을 쓰지 않으므로 새 앱에서도 teleport는 예전처럼 정지 상태입니다.
- mock_ac와 `dyn_platform.py`도 같은 규칙으로 실행합니다(mock은 타이어가 없어 횡속도가 시상수 0.3 s로 줄어듦). 시험: `ros_relay_e2e_test` `SimCommandVelocity`, `test_core` `test_sim_command_velocity_extension`, `tests/python/test_sim_velocity.py`(slow, dyn_platform, 도메인 66).
- 앱은 파일을 바꾸면 CSP가 다시 불러오므로(위 "Lua 로딩") 게임을 다시 시작할 필요가 없습니다. 설치 뒤 CSP 로그의 "Reloading Lua script [App: AC Autonomy Lab]"로 확인했습니다.
- `dyn_platform.py`의 `/ac/sim/command_result` stamp는 명령이 처음 보이는 프레임(적용하고 한 스텝 뒤 발행하는 프레임)의 시각입니다. 그래서 "결과 stamp 이후 첫 프레임"이 명령 뒤 상태입니다. 그 첫 프레임은 이미 물리 한 스텝(1/60 s) 뒤입니다(게임도 같음).
- 게임 확인(2026-12-04, ACL Proving Ground, ucm_2016): `TELEPORT`를 6 m/s, β 10°로 보내면 결과 stamp의 프레임에서 β 9.0°, 속도 5.94 m/s, 요레이트 −0.075 rad/s였습니다. 처음 두 프레임은 β를 유지하고, 그 뒤 타이어 힘으로 줄어듭니다(4프레임째 4.6°). `vx = vy = 0` teleport는 속도 0입니다. `SET_VELOCITY` 킥은 주행 중 다음 프레임에 확인됩니다(세계 속도 오차 0.01–0.20 m/s, docs/10 15.9).

### 게임에서 반드시 확인해야 함 (미검증)

- **teleport 직후 바로 기동:** 움직이던 차, 경사·연석 위, 트랙 밖에서 돌아오는 teleport는 아직 시험하지 않았습니다.
- **정지 상태의 클러치·시동 꺼짐:**
  - 정지 출발(`full_throttle`, `start_speed_mps: 0`)이 실제 차량에서 되는지 봅니다.
  - `coast_down`의 `driveline` (clutch / neutral / in_gear)이 의도대로 동작하는지 봅니다.
- **실험 영역 경계:** 벽·연석·잔디에 걸린 차가 teleport로 매번 복구되는지 봅니다.
- **실제 타이어 슬립:**
  - 스핀 판정 한계(`max_yaw_rate_radps`, `max_sideslip_deg`)가 실제 차에서 너무 민감하거나 둔하지 않은지 봅니다.
  - `steady_state_circle`의 `stop_at_sideslip_deg`도 같은 관점에서 확인합니다.
- **제어기 이득:**
  - pure pursuit·cte 이득과 속도 PI(`controller.*`)는 mock 운동학 모델 기준입니다.
  - 실제 m17c에서 PREP 수렴(`prep_settle_s`, 허용오차)과 TRANSFER 합류를 확인합니다.
- **Endurance 직선 길이:** 직선이 43~53 m라서 종방향 기동은 대부분 경로 끝 보호로 `truncated` 처리됩니다. 결과를 보고 속도와 시간을 조정합니다.
- **게임 재시작 명령:** `--ac-restart-cmd`로 지정한 명령이 사람 없이 Practice 세션까지 들어가는지 확인합니다.

## 6. 실험 계획 형식 (`experiments/plans/*.json`)

좌표는 모두 ENU입니다 (x = AC X, y = −AC Z). `/ac/ground_truth/ego/pose`와 같은 좌표계이고, `yaw_deg`는 +x에서 반시계 방향입니다.

- `_`로 시작하는 키는 주석으로 무시합니다.
- 모르는 키는 경고로 알려 줍니다.

```jsonc
{
  "name": "fsk_skidpad_lateral",
  "track_id": "FSK-2026-Skidpad", "car_id": "m17c",
  "plan_repeats": 20,               // 전체 기동 목록을 몇 번 반복할지 (pass)
  "max_attempts_per_run": 3,        // ok/aborted 시도 한도
  "shuffle": false, "seed": 1,      // pass 안에서 런 순서 섞기
  "safe_area": [                    // 원·다각형의 합집합
    { "type": "circle", "center": [8.14, 2.91], "radius": 12.0 },
    { "type": "polygon", "points": [[x, y], ...] }
  ],
  "start_poses": { "crossing_right": { "x": -0.25, "y": -0.35, "yaw_deg": 111.2 } },
  "routes": {
    "circle_right": { "type": "circle", "center": [8.14, 2.91], "radius": 9.0, "direction": "cw" },
    "straight_a":   { "type": "line", "start": [x, y], "heading_deg": 7.9, "length_m": 43.0 }
  },
  "limits": { "max_speed_mps": 13, "max_yaw_rate_radps": ..., "max_sideslip_deg": ..., "spin_hold_s": ...,
              "stale_state_s": ..., "settle_hold_s": ..., "safe_area_margin_m": ..., "route_end_margin_m": ...,
              "timeouts_s": { "reset": .., "settle": .., "arm": .., "prep": .., "excite": .., "recover": .., "disarm": .. } },
  "reset": { "methods": ["teleport", "reset_to_track", "restart_session"], "pos_tolerance_m": ..,
             "yaw_tolerance_deg": .., "result_timeout_s": .., "max_consecutive_failures": .., "fuel_mult": ..,
             "max_rounds": .., "retry_backoff_s": .., "failure_pause_s": .. },
  "controller": { "lookahead_*", "cte_gain", "speed_kp", "speed_ki", "prep_*", "transfer_*", ... },
  "maneuvers": [
    { "name": "step_steer_right", "type": "step_steer", "route": "circle_right", "start_pose": "crossing_right",
      "repetitions": 1, "enabled": true,
      "params": { "hold_s": 2.0 },
      "grid": { "speed_mps": [5, 7, 9], "amplitude_norm": [-0.06, 0.06] } }   // 데카르트 곱으로 전개
  ]
}
```

### 기동 종류와 주요 파라미터

| type | 설명 | 주요 params (기본값) |
| --- | --- | --- |
| `step_steer` | 조향 계단 | `speed_mps` 8, `amplitude_norm`, `pre_s` 0.5, `ramp_s` 0.05, `hold_s` 2, `release` true, `post_s` 1 |
| `ramp_steer` | 조향 램프 (준정상 선회) | `rate_norm_per_s` 0.03, `max_steer_norm` 0.5, `hold_s` 1, `direction` auto |
| `chirp` | 주파수 스윕 | `f0_hz` 0.2, `f1_hz` 3, `duration_s` 20, `sweep` log/linear, `taper_s` 1 |
| `multisine` | 다중 정현 (주기 격자) | `f_min_hz` 0.1, `f_max_hz` 3, `n_freqs` 12, `period_s` 10, `periods` 3, `phase` schroeder/random |
| `prbs` | 최대 길이 PRBS | `bit_s` 0.2, `order` 7 (3–15), `periods` 1 |
| `coast_down` | 타력 감속 | `speed_mps` 12, `end_speed_mps` 2, `driveline` clutch/neutral/in_gear, `max_duration_s` 60 |
| `full_throttle` | 전개 가속 | `start_speed_mps` 0, `end_speed_mps` 14, `throttle` 1, `max_duration_s` 20 |
| `brake_step` | 브레이크 계단 | `speed_mps` 10, `brake` 0.5, `pre_s` 0.5, `end_speed_mps` 1 |
| `steady_state_circle` | 일정 반경 속도 램프 | `speed_mps` 6, `end_speed_mps`, `ramp_rate_mps2` 0.15, `stop_at_steer_norm` 0.95, `stop_at_sideslip_deg` |

`step_steer`, `ramp_steer`, `chirp`, `multisine`, `prbs`는 공통 옵션을 받습니다.

- `channel`: `steer` 또는 `throttle`
- `throttle_mode`: `hold_speed` 또는 `trim`
- `feedback_fraction`, `amplitude_norm`, `pre_s`, `post_s`

## 7. 결과 파일

세션 폴더는 `bridge/recordings/experiments/<세션>/`입니다.

| 파일 | 내용 |
| --- | --- |
| `runs.jsonl` | 런 하나에 한 줄입니다. 항목은 다음과 같습니다. 파라미터(전개 후 실제 값), status/reason, 리셋 방법·시도, 단계별 시각(`stamp_ns`, `frame_index`), EXCITE 구간 요약(trim, 속도, 최대 요레이트·횡슬립, 평균 cte, `truncated`), disarm 사유. |
| `events.jsonl` | 모든 이벤트입니다. `/ac/experiment/event`와 같은 내용입니다. |
| `status.json` | 현재 상태입니다. 단계, 일시정지 사유, 리셋 방법 통계, capability 탐지 결과가 들어 있습니다. |
| `plan.json`, `session.json` | 사용한 계획 사본과 시작 이력 |
| `bags/bag_NNN/*.mcap` | 상태 토픽과 실험 마커 녹화입니다(`-s mcap --storage-preset-profile zstd_fast`). 기본 15분마다 분할합니다. |
| `logs/*.log`, `supervisor.log`, `ALERT.txt` | 프로세스 로그와 경고 |
| `REPORT.md` | 아침 보고서입니다. 기동별 ok/aborted, 중단 사유, 리셋 방법, disarm 사유, 일시정지, 재시작, 파일 목록을 담습니다. |

MCAP에서 각 런의 구간을 잘라내는 방법은 두 가지입니다.

- `/ac/experiment/event`의 `excite_start` / `excite_end` 마커를 씁니다. `run_id`로 구분합니다.
- `runs.jsonl`의 `stamp_start_ns` / `stamp_end_ns`를 씁니다.

마커의 header stamp는 `/ac/vehicle/state`와 같은 시계입니다.

## 8. 공유메모리 이름 분리 (`AC_AUTONOMY_SHM_NAMESPACE`)

`ac_relay`와 `mock_ac`는 이 환경 변수가 있으면 모든 매핑 이름 뒤에 `_<ns>`를 붙입니다. 예: `Local\AC_Autonomy_State_e2e73`.

- 게임 속 CSP 앱은 항상 기본 이름만 씁니다. 따라서 테스트와 mock 실행은 게임이 켜져 있어도 게임 차량을 움직이지 않습니다.
- `mock_ac`는 같은 이름에 살아 있는 다른 생산자(게임 등)가 있으면 종료 코드 3으로 시작을 거부합니다. `--force-shared`로 강제할 수 있습니다.
- 실제 게임 실행에서는 이 변수를 설정하지 마십시오. 수퍼바이저는 이 변수가 있으면 실제 모드 시작을 거부합니다.
