# 14. 액추에이터 층 (`actuator.py`, 차량 프로파일)

게임을 건드리지 않고, 실차의 조향 모터·EPS와 페달 액추에이터의 한계를 **게임 밖에서** 모델링해 제어기·정책을 그 한계에 맞춰 개발하고 시험하기 위한 층입니다. 같은 모델 하나를 게임 앞, DynEnv 앞, DynEnv 모델 안(플랜트 블록), MPC의 입력 변화율 한계, 모방학습 DR, 시스템 식별에 모두 씁니다.

| 파일 | 하는 일 |
|---|---|
| `apps/laplab/actuator.py` | 액추에이터 모델(배치), 프로파일 스키마 `laplab-vehicle-profile/1` 검증, `ActuatedDriver`(가상 액추에이터), DynEnv 블록(`attach`), DR 샘플러, MPC·trim용 한계 변환, 로그에서의 식별(`ident`) |
| `docs/profiles/fs_eps_example.json` | 예시 프로파일. **지어낸 둥근 숫자**이며 어떤 차나 게임에서 잰 값이 아님 |
| `tests/python/test_actuator.py` | 합성 데이터 테스트 |

## 1. 왜 게임 밖에서 모델링하는가

- AC의 조향은 거의 이상적입니다. 명령 후 1 프레임 전송 지연, 주행 중 다음 프레임에 계단 입력의 ~76 %에 닿는 짧은 컴플라이언스 지연(DynEnv /2의 `steering.compliance_tau_s`, docs/12)뿐이고 **변화율 제한이 없습니다.** 페달도 같습니다. 게임 안에서 식별할 액추에이터 한계가 없습니다.
- 실차(FS 무인차의 조향 모터/EPS)에는 있습니다: 전송 지연, 위치 제어 루프의 1·2차 응답, 부하에 따라 떨어지는 변화율 포화(속도·횡력이 크면 복원 토크가 커짐, 정지 상태에서는 dry-park 토크로 가장 느림), 백래시·데드밴드. 페달: 모터 토크 응답, 브레이크 유압 지연·변화율.
- 그래서 체인을 둘로 나눕니다. **명령 → [액추에이터] → 적용 명령 → [플랜트: 게임 또는 DynEnv]**. 플랜트 쪽(게임의 1 프레임 지연과 컴플라이언스, DynEnv의 `delay_frames`·`compliance_tau_s`)은 그대로 두고, 실차 액추에이터는 이 층이 맡습니다. dynfit도 이미 명령 → 측정 바퀴각 지도(`fit_steering`, `fit_steering_compliance`)를 섀시·타이어와 따로 맞추므로 같은 경계입니다.
- 모든 값은 정규화 명령 단위(조향 [-1, 1], 스로틀·브레이크 [0, 1], 게임과 같은 단위)라서 게임 앞에도 그대로 놓입니다. 게임 자체는 바꾸지 않습니다.

## 2. 모델

조향 (프레임마다, 내부 sub-step):

```
u_d = u_cmd 를 round(delay_s / frame_dt) 프레임 늦춤
e   = u_d - x,   데드밴드: e <- sign(e) max(|e| - deadzone, 0)
model none:          x <- x + e                    (변화율 제한만)
      first_order:   x <- x + (1 - exp(-h/tau_s)) e
      second_order:  xd <- xd + h (wn^2 e - 2 zeta wn xd),  x <- x + h xd   (semi-implicit, wn h <= 0.15)
|dx/dt| <= rate_max * frac(v, ay),   frac = max(min_frac, table(|v|) * (1 - k_v |v| - k_ay |ay|))
|x| <= limit,  백래시(전체 유격 b): y <- clip(y, x - b/2, x + b/2),  출력 y
```

페달(스로틀, 브레이크 각각): 지연 → 1차 지연(`tau_s`) → 변화율 `rate_up` / `rate_down`(1/s) → [0, 1].

- 각 채널은 첫 명령에서 시작합니다(시작 과도 없음). 0이거나 없는 값은 그 단을 끕니다. **빈 블록은 항등**이고 `Actuator.apply()`는 명령 객체를 그대로 돌려줍니다(비트 단위 동일).
- 좌우 대칭: 조향 출력은 입력과 ay의 부호를 뒤집으면 정확히 부호만 뒤집힙니다(테스트).
- 배치: `Actuator(block, n)`, 파라미터도 스칼라 또는 (n,) 배열 → 식별 그리드 탐색이 열마다 다른 파라미터로 한 번에 돕니다.
- 부하 신호: DynEnv 블록은 참 상태(`vx`, 저역통과된 `ay`), `ActuatedDriver`는 받은 관측(`vx`, `vx * yaw_rate`; 게임과 무잡음 조건에서는 참값).

## 3. 프로파일 스키마 `laplab-vehicle-profile/1`

```json
{
 "format": "laplab-vehicle-profile/1", "name": "...", "notes": "...", "frame_dt": 0.016667,
 "actuator": {
  "steer": {"delay_s": 0.02, "model": "second_order", "wn_rad_s": 25, "zeta": 0.8, "rate_max": 2.0,
            "rate_derate": {"k_v": 0.01, "k_ay": 0.02, "min_frac": 0.35, "v_knots": [0, 2, 5], "v_scale": [0.6, 0.9, 1]},
            "backlash": 0.004, "deadzone": 0.002, "limit": 1.0},
  "throttle": {"delay_s": 0.01, "tau_s": 0.04, "rate_up": 6, "rate_down": 10},
  "brake": {"delay_s": 0.03, "tau_s": 0.08, "rate_up": 4, "rate_down": 6}
 },
 "dr": {"steer.rate_max": {"scale": [0.7, 1.3], "log": true}, "steer.delay_s": {"add": [0, 0.034]},
        "steer.zeta": {"range": [0.6, 1.0]}, "steer.rate_derate.k_ay": {"scale": [0.5, 1.5]}}
}
```

- 모르는 키는 오류입니다(오타가 조용히 "꺼짐"이 되지 않도록). `model`은 `none | first_order | second_order`; `first_order`는 `tau_s > 0`, `second_order`는 `wn_rad_s, zeta > 0`이 필요합니다.
- `rate_max`는 정규화 조향/초(무부하 공칭값), 감액은 `rate_derate`. 표(`v_knots`/`v_scale`)는 속도에 따른 배율(정지에서 느린 실차 특성)입니다.
- `dr`: `<채널>.<파라미터>`(또는 `steer.rate_derate.<k_v|k_ay|min_frac>`)마다 `scale`(곱), `add`(더함), `range`(대체) 중 하나 + 선택 `log`(로그 균등).
- 확인: `pixi run python apps/laplab/actuator.py show docs/profiles/fs_eps_example.json [--model <모델.json>]` → 검증과 속도별 MPC·trim 한계.

## 4. 쓰는 곳

### 4.1 가상 액추에이터 (bench / robust / drive.py, DynEnv와 게임 동일)

후보에 `act_profile=<profile.json>`을 붙이면 `bench.driver_stack`이 드라이버 스택 바깥에 `actuator.ActuatedDriver`를 씌웁니다. driver_stack을 쓰는 모든 하네스(bench, robust, drive.py의 DynEnv와 게임)에서 똑같이 동작합니다.

```powershell
pixi run python apps/laplab/drive.py --env dyn:<model.json> --event skidpad:skidpad_std:fs --episodes 3 `
  --cand "name=trim_eps,driver=trim,params=<best.json>,act_profile=docs/profiles/fs_eps_example.json" --record trim_eps
pixi run python apps/laplab/bench.py --suite standard --cand "name=a,driver=trim,params=<best.json>,act_profile=<prof.json>" ...
```

- 기록: 결과 meta의 candidate에 `act_profile` 경로, drive.py meta.json의 `act_profile`(프로파일 내용)과 `act_plant`, 에피소드마다 `act`(조향 지연 RMS·최대, 변화율 포화 비율). 프레임 로그의 `cmd`는 **액추에이터를 지난 명령**(플랜트가 받은 것), `log__act_cmd_steer/throttle/brake`는 **드라이버가 낸 명령**, `log__act_rate`는 그 순간의 조향 변화율 한계입니다.
- 추정기(`est=`)는 드라이버가 낸 명령으로 지연 보상을 합니다(실차 제어기도 측정 조향각을 따로 받지 않는 한 같은 처지). 액추에이터를 아는 제어기는 직접 모델링해야 합니다(4.3).
- 드라이버 체인 안에 `set_actuator(profile)` 메서드가 있는 드라이버는 감쌀 때 프로파일을 한 번 받습니다(MPC가 입력 한계를 맞추는 고리).

**중복 적용 금지 규칙.** 두 층의 의미를 이렇게 정합니다.

- 프로파일 래퍼(`act_profile`) = **실차의 액추에이터**. 플랜트 앞에 한 번.
- DynEnv 모델의 `actuator` 블록 = **플랜트의 액추에이터**(예: 실차 데이터로 맞춘 모델이 자기 액추에이터를 품을 때, 또는 DR).
- 둘 다 있으면(act_profile 후보 + 블록 있는 모델) 하네스가 모델 블록을 끄고(`actuator.bypass_plant_block`, `row["act"]["plant_block"] = "bypassed"`) 프로파일만 적용합니다. 그래서 같은 후보는 블록이 있든 없든 DynEnv와 게임에서 똑같이 액추에이터를 한 번 지납니다(테스트 `test_no_double_apply`).

### 4.2 DynEnv 모델 블록

`actuator.attach(model, profile)`은 모델 사본에 `"actuator"` 블록을 넣습니다(항등이면 뺌). DynEnv.step은 명령을 블록에 먼저 통과시킨 뒤 기존 전송 지연 큐에 넣습니다. 블록이 없거나 항등이면 기존 코드 경로 그대로입니다(format /1, /2 파일 모두 비트 단위 동일, 회귀 테스트). dynfit의 배치 롤아웃은 블록을 쓰지 않습니다(DynEnv.step 전용).

### 4.3 MPC (`apps/laplab/mpc/`, A2 담당)

`actuator.mpc_limits(profile, dyn_model, v, ay, u_range=1.0, margin=1.0)`:

- `ddelta_max` [rad/s, 앞바퀴 평균각] = margin × 조향 변화율(v, ay) × 모델 조향 지도 `a1 u + a3 u^3`의 |u| ≤ u_range에서 가장 작은 기울기(보수적: 액추에이터가 못 내는 속도를 요구하지 않음). `model_st.StParams.steer_delta`와 같은 지도입니다.
- `dfx_max` [N/s] = margin × min(스로틀 변화율 × v에서의 풀 스로틀 구동력, 브레이크 변화율 × 풀 브레이크 힘), 각 변화율은 up/down 중 느린 쪽.
- `steer_delay_frames`, `pedal_delay_frames`: MPC 자신의 입력 지연(`d_steer`, `d_pedal`, 추정기 `est_delay`)에 **더할** 프레임. `steer_bw_rad_s`: 대역폭(참고, `w_ddelta` 조정에).
- 한계가 없는 항목은 `None`(솔버 값 유지). `OcpConfig.ddelta_max/dfx_max`는 런타임 값이라 매 풀이마다 현재 (v, ay)로 갱신할 수 있습니다.

### 4.4 trim (MPC 폴백)

`TrimDriver`의 `params["tr_steer_rate"]`(정규화/초, 기본 0 = 꺼짐, 그때는 명령이 바뀌지 않음; 테스트). `actuator.trim_steer_rate(profile, v, ay, margin=0.9)`가 값을 줍니다. `trim.steer_prev`는 slew의 출발점이며, 다른 명령이 실행된 경우(MPC가 trim으로 넘길 때) 호출자가 실행된 조향으로 맞춥니다.

### 4.5 모방학습 DR (`apps/laplab/policy/`, B2 담당)

에피소드마다 `prof_k = actuator.sample_profile(base_profile, rng)`(결정적, `dr` 범위 적용, 뽑은 값은 `prof_k["sampled_from"]["draw"]`) → `m = actuator.attach(m, prof_k)` → `DynEnv(m)`. 플랜트 블록으로 넣으므로 교사·학생 드라이버 스택은 그대로이고, 기존 지연 DR(`robust.add_delay`, 게임 전송 지연 쪽)과 겹치지 않습니다. 뽑은 블록은 에피소드 메타에 기록합니다.

### 4.6 시스템 식별 캠페인 (플래그 뒤에서만)

기본 카탈로그와 실행 ID는 그대로입니다(`build_catalog` 불변, 액추에이터 종류는 `KINDS`가 아닌 `ACT_KINDS`, `GROUPS`도 불변이라 sysid_ident의 묶음 빼기도 그대로). 옵션은 **새 계획을 만들 때만** 작용합니다(`plan.json`이 있으면 그대로 이어 달림).

- `--act-probe`: 계획 맨 앞에 액추에이터 probe(그룹 `actuator`, role `act_probe`): 명령 변화율을 올려 가는 삼각파 램프 `act_ramp`(0.25…8 /s; 측정 기울기가 따라오지 못하는 곳이 변화율 한계)와 작은 빠른 chirp `act_chirp`(0.5→8 Hz; 대역폭·위상 지연). 정지(브레이크, dry-park 부하), 큰 원 두 속도, 작은 원에서 ~0.6 ay_lim(횡하중 아래 변화율).
- `--act-profile <prof.json>` 또는 `--act-steer-rate <1/s>`: 계단 조향과 PRBS를 변화율 제한 모양으로(`slew` = 0.8 × 조향 변화율; 프로파일이면 정지와 (0.7 v_top, 0.5 ay_lim) 중 느린 값). PRBS 비트는 제한된 전이 시간의 두 배 이상으로 늘립니다.
- probe에서 측정 바퀴각은 bag에만 있으므로(관측 Obs에는 없음) 한계는 오프라인으로 식별합니다: probe 세션 → `campaign.py --post-only` → `actuator.py ident` → 프로파일 → 다음 세션 `--act-profile`.

```powershell
pixi run python apps/laplab/campaign.py --session act_probe1 --act-probe --only actuator --agent sysid-act
pixi run python apps/laplab/campaign.py --post-only act_probe1
pixi run python apps/laplab/actuator.py ident --npz <act_probe1의 npz들> --model <dyn 모델.json> --out <prof.json>
pixi run python apps/laplab/campaign.py --session c2 --act-profile <prof.json> --agent sysid-campaign
```

게임에서는 식별 결과가 "변화율 제한 없음, 지연 1–2 프레임, 짧은 1차 지연"으로 나와야 정상입니다(AC가 이상적이므로) — 파이프라인 점검용입니다.

## 5. 실차 식별 절차

1. 로그: 조향 명령과 **조향각 센서**(또는 모터 엔코더)를 같은 시간축에, 페달 명령과 실제 스로틀(모터 토크 요청/응답)·브레이크 압력을 기록합니다. bagdata npz 형식(`cmd_steer`, `w_steering_angle_rad` 또는 `steer_deg`, `cmd_throttle/throttle`, `cmd_brake/brake`, `vx`, `r`, `man_kind`)으로 맞추면 `ident`를 그대로 씁니다. 정규화는 모델 조향 지도의 역(`--model`) 또는 풀 명령 때의 각(`--steer-lock-deg`)으로.
2. 기동: `--act-probe` 캠페인을 그대로(공터, 정지 → 저속 → 원 위 횡하중). 정지 램프부터 시작해 액추에이터 과열·전류 한계를 확인하며 진행합니다.
3. `actuator.py ident`: 지연(프레임) × 변화율(데이터의 고백분위 후보, 또는 없음) × 1차 `tau`(또는 `--order 2`로 `wn, zeta`) × 백래시 그리드를 배치로 시뮬레이션해 RMS 최소를 고르고(`_rms`와 항등 대비 `_rms_identity`를 함께 보고), 포화된 램프 구간들로 `rate_max (1 - k_v |v| - k_ay |ay|)`를 최소제곱으로 맞춥니다(포화 구간 3개 이상일 때). 페달도 같은 방식(지연 × tau × 변화율). 데드밴드는 그리드에 없으니 작은 계단으로 따로 봅니다.
4. 결과 프로파일에 DR 범위(`dr`)를 식별 불확실성(반복 간 산포, 온도·배터리 전압에 따른 변화)만큼 붙여 4.5의 학습과 bench의 강건성 조건에 씁니다.
5. 같은 프로파일을 `act_profile=`로 DynEnv·게임 시험에, `mpc_limits`로 MPC에, `trim_steer_rate`로 폴백에 씁니다. 실차에서는 이 층을 끄고(액추에이터가 실물이므로) 같은 제어기를 그대로 올립니다.

## 6. 한계와 주의

- 프레임 단위 모델입니다(60 Hz, 지연은 프레임으로 반올림). 실차 제어 주기가 다르면 `frame_dt`를 맞춥니다.
- 부하 감액은 속도·횡가속의 선형 + 속도 표입니다. 실제 EPS의 전류 제한·열 감액·배터리 전압 의존은 DR 범위로 덮습니다.
- 백래시는 위치 유격만입니다(유격 안에서 바퀴가 타이어 힘으로 움직이는 효과는 없음).
- 게임에서 액추에이터 시험 시 전체 지연 = 프로파일 지연 + AC의 1 프레임. DynEnv에서는 프로파일 지연 + 모델 `delay_frames`(=1)로 같습니다.
