# 15. 우리 차: 사양 → 모델 (`vehicle_spec.py`, V1)

팀의 실차가 모양과 성능 수치를 갖추면 시뮬레이터, MPC, 정책, 액추에이터, 센서 장착을 모두 그 차에 다시 맞춰야 합니다. 이 문서는 팀이 CAD·데이터 시트로 줄 수 있는 값을 한 파일(사양, `laplab-vehicle-spec/1`)로 받고, 거기서 랩이 쓰는 모든 모델을 만드는 경로입니다. 실차 식별 전 "사양만으로 만든 모델"이 얼마나 틀릴지(day-one 갭)는 AC 차의 평문 데이터 파일을 대리 사양으로 써서 미리 쟀습니다(§5). AC → 실차 계획 전체는 docs/16입니다.

| 파일 | 하는 일 |
|---|---|
| `apps/laplab/vehicle_spec.py` | 스키마(`FIELDS`)·검증, 사양 → DynEnv /2 모델·액추에이터 프로파일·MPC 설정·센서 프리셋 조각, 불확실성 → DR 범위·추첨, 사전 × 식별 융합(`fuse`), 포함 검사(`coverage`), dynfit용 사전값(`dynfit_priors`), 게임 차 → 대리 사양(`from_ac`, 로컬 전용) |
| `apps/laplab/spec_eval.py` | 사양 모델 vs 게임·식별 모델: 한계 ay 표, hold-out rollout, 가속, 민감도(항목별 범위 끝), 블록 치환(갭 원인) |
| `docs/profiles/fs_spec_example.json` | 예시 사양. **지어낸 숫자**(4WD 허브 모터 전기 FS 차), 스키마의 모든 블록을 보임 |
| `tests/python/test_vehicle_spec.py` | 합성 사양 테스트(검증, 단위 오류, 빌드, DynEnv 주행, DR, 융합, 합성 INI 폴더로 from_ac) |

```powershell
pixi run python apps/laplab/vehicle_spec.py validate <spec.json>
pixi run python apps/laplab/vehicle_spec.py build <spec.json> -o <dir>          # <name>_dyn.json, _profile.json, _mpc.json, _sensors.json, _build.json
pixi run python apps/laplab/vehicle_spec.py sample <spec.json> -n 16 --seed 0 -o <dir>   # DR 모델 묶음
pixi run python apps/laplab/vehicle_spec.py fields                              # 아래 표
pixi run python apps/laplab/spec_eval.py --spec <spec.json> --ref <식별 모델.json> [--subst] [--sens]
```

## 1. 스키마 `laplab-vehicle-spec/1`

- JSON, SI 단위. 단위는 키 접미사에 있습니다(`_kg`, `_m`, `_deg`, `_nm`, `_kw`, `_rpm` …). 모르는 키는 오류(접미사를 빼먹은 `mass`도 오류)이고, 값마다 상식 범위가 있어 단위 실수(질량을 g로, 각도를 rad로, 비율을 %로)를 잡습니다.
- 숫자 하나는 맨 숫자 또는 `{"value": x, "unc": {"abs": a} | {"rel": r} | {"range": [lo, hi]}, "source": "cad|datasheet|measured|estimate"}`. `unc`는 DR 균일 범위의 ± 반폭입니다(사전 분포에서는 약 2σ로 봄).
- `unc`가 없으면 스키마의 기본 불확실성, 선택 항목이 없으면 기본값과 (대개 더 넓은) 기본 불확실성을 씁니다. 빌드 보고서(`_build.json`)의 `defaults_used`에 다 나열되므로 조용히 가정되는 값은 없습니다.
- 타이어는 최소 집합(피크 마찰, 하중 감도 지수, 피크 슬립각 또는 코너링 강성, 피크 슬립비, relaxation length) 또는 `mf` 블록(TTC식 Magic Formula 계수, Pacejka 2002 이름: FNOMIN, PDY1/2, PKY1/2, PCY1, PEY1/2, PDX1/2, PKX1–3, PCX1, PEX1, LMUY/LMUX, `unc_rel`). `mf`는 최소 집합으로 줄입니다(기준 하중의 마찰, 0.5–1.5 FNOMIN에서 로그-로그로 맞춘 하중 지수, 코너링·슬립 강성과 형상 C·E로 피크 슬립). `surface_mu_scale`은 시험대 → 노면 마찰 배율입니다(TTC 벨트 원시 계수는 보통 0.6–0.7배를 씀; 팀이 정하고 넓게 둠). 코너링 강성을 준 경우 배율은 마찰만 바꾸고 강성은 유지합니다(MF의 LMUY처럼).
- 파워트레인은 축마다 `motors`, `motor_on`(`axle` 차동 / `wheel` 허브), `gear_ratio`, `efficiency`, 모터 축 토크 곡선(`torque_curve_rpm`, `torque_curve_nm`), `rotor_inertia_kgm2`, `coast_regen_nm`, 불확실성 손잡이 `torque_scale`; 전체 `power_limit_kw`(축전지, FS 80 kW)·`power_efficiency`, `rear_coupling`(`independent | open | lsd | spool`).
- 액추에이터(`actuator`)는 **물리 단위**(조향 변화율 `rate_max_deg_s`, `backlash_deg`, `deadzone_deg`는 바퀴각 기준)로 받아 정규화 프로파일 `laplab-vehicle-profile/1`(docs/14)로 바꿉니다. `dr`도 같은 키를 받습니다.
- 센서(`sensors`)는 프리셋과 같은 키(`imu`, `gnss`, `cameras`, `lidars`, `cone_detector`), 장착은 base_link(뒤 차축 중심 아래 지면점, FLU) 기준 `mount_pos_base_m`·`mount_rpy_deg`. `mount_unc_m`·`mount_unc_deg`는 콘 검출기 외부 파라미터 편향 DR이 됩니다.
- `simulator`는 차가 아니라 시뮬레이터·측정 인터페이스입니다(프레임 dt, 전송 지연 프레임, 보고 슬립비 지연, vy 보고 점).
- Ix, Iy, 차 높이, 조향비는 지금 DynEnv(평면 모델)에 쓰이지 않지만 받아 둡니다(AC 모드 §8, 장래 롤·피치 모델).

| key | unit | required | default | default unc | doc |
|---|---|---|---|---|---|
| `chassis.mass_kg` | kg | yes |  | rel 0.02 | mass as driven (driver / ballast included) |
| `chassis.front_weight_fraction` | - | yes |  | abs 0.01 | static front axle load / total |
| `chassis.cg_height_m` | m | yes |  | abs 0.02 | CG height above ground, static |
| `chassis.iz_kgm2` | kg m^2 |  |  | rel 0.25 | yaw inertia (CAD). Missing: m lf lr with +-25 % |
| `chassis.ix_kgm2` | kg m^2 |  |  | rel 0.25 | roll inertia (not used by DynEnv yet) |
| `chassis.iy_kgm2` | kg m^2 |  |  | rel 0.25 | pitch inertia (not used by DynEnv yet) |
| `chassis.wheelbase_m` | m | yes |  | abs 0.005 | wheelbase |
| `chassis.track_front_m` | m | yes |  | abs 0.005 | front track |
| `chassis.track_rear_m` | m | yes |  | abs 0.005 | rear track |
| `dimensions.width_m` | m |  | 1.4 | abs 0.02 | overall width (corridor half width = /2) |
| `dimensions.front_overhang_m` | m |  | 0.55 | abs 0.02 | nose ahead of the front axle |
| `dimensions.rear_overhang_m` | m |  | 0.45 | abs 0.02 | tail behind the rear axle |
| `dimensions.height_m` | m |  | 1.2 | abs 0.05 | overall height (sensor views, AC mod) |
| `suspension.roll_stiffness_front_share` | - |  | 0.5 | abs 0.1 | front share of the total roll stiffness (springs + ARB) = front share of lateral load transfer |
| `suspension.load_tau_s` | s |  | 0.03 | abs 0.02 | load transfer lag (roll / pitch response) |
| `tyres.{axle}.mu_y_peak` | - | yes |  | rel 0.1 | peak lateral friction at fz_ref_n |
| `tyres.{axle}.mu_x_peak` | - | yes |  | rel 0.1 | peak longitudinal friction at fz_ref_n |
| `tyres.{axle}.fz_ref_n` | N | yes |  | rel 0.0 | reference load of the friction values |
| `tyres.{axle}.load_sens_exp_y` | - |  | 0.8 | abs 0.08 | mu_y(Fz) = mu_y_peak (Fz / fz_ref)^(exp - 1) |
| `tyres.{axle}.load_sens_exp_x` | - |  | 0.8 | abs 0.08 | same, longitudinal |
| `tyres.{axle}.alpha_peak_deg` | deg |  |  | rel 0.2 | slip angle of the peak lateral force (or give cornering_stiffness_n_per_rad) |
| `tyres.{axle}.cornering_stiffness_n_per_rad` | N/rad |  |  | rel 0.15 | dFy/dalpha at alpha 0, at fz_ref_n (used when alpha_peak_deg is missing) |
| `tyres.{axle}.kappa_peak` | - |  | 0.12 | abs 0.04 | slip ratio of the peak drive/brake force |
| `tyres.{axle}.shape_c_y` | - |  | 1.45 | abs 0.12 | MF shape factor C (lateral) |
| `tyres.{axle}.shape_e_y` | - |  | -0.5 | abs 0.4 | MF curvature E (lateral) |
| `tyres.{axle}.shape_c_x` | - |  | 1.55 | abs 0.12 | MF shape factor C (longitudinal) |
| `tyres.{axle}.shape_e_x` | - |  | 0.0 | abs 0.4 | MF curvature E (longitudinal) |
| `tyres.{axle}.relax_length_m` | m |  | 0.15 | abs 0.1 | lateral relaxation length |
| `tyres.{axle}.radius_m` | m | yes |  | abs 0.003 | loaded rolling radius |
| `tyres.{axle}.wheel_inertia_kgm2` | kg m^2 |  | 0.25 | rel 0.2 | tyre + rim + hub + brake disc spin inertia (motor rotor added from the powertrain) |
| `tyres.{axle}.surface_mu_scale` | - |  | 1.0 | abs 0.1 | test rig -> road friction factor on mu (TTC belt vs asphalt; 0.6-0.7 is common for raw TTC fits) |
| `tyres.{axle}.drive_mu_scale` | - |  | 1.0 | abs 0.05 | friction scale under drive slip |
| `aero.cla_m2` | m^2 |  | 0.0 | rel 0.2 | downforce coefficient x area (positive = down) |
| `aero.cda_m2` | m^2 |  | 1.0 | rel 0.2 | drag coefficient x area |
| `aero.balance_front` | - |  | 0.45 | abs 0.08 | front share of the downforce |
| `aero.air_density_kg_m3` | kg/m^3 |  | 1.2 | abs 0.03 | air density |
| `aero.rolling_resistance_coeff` | - |  | 0.015 | abs 0.005 | rolling resistance F = c m g |
| `powertrain.{axle}.motors` | count |  |  | abs 0 | motors on this axle (1 = through a diff) |
| `powertrain.{axle}.gear_ratio` | - |  | 1.0 | rel 0.0 | motor turns per wheel turn |
| `powertrain.{axle}.efficiency` | - |  | 0.95 | abs 0.03 | motor shaft -> wheel efficiency |
| `powertrain.{axle}.torque_scale` | - |  | 1.0 | abs 0.05 | uncertainty knob on the whole torque curve (inverter calibration) |
| `powertrain.{axle}.rotor_inertia_kgm2` | kg m^2 |  | 0.0 | rel 0.2 | motor rotor inertia (reflected x gear_ratio^2 to the wheel) |
| `powertrain.{axle}.coast_regen_nm` | N m |  | 0.0 | rel 0.3 | motor braking torque per motor at zero pedal (coast / regen) |
| `powertrain.power_limit_kw` | kW |  |  | rel 0.03 | accumulator power limit (FS: 80) |
| `powertrain.power_efficiency` | - |  | 0.9 | abs 0.04 | accumulator -> wheel efficiency |
| `powertrain.lsd_c0_nm_s_per_rad` | N m s/rad |  | 2.0 | rel 0.5 | rear coupling (rear_coupling = lsd): viscous part |
| `powertrain.lsd_c1_s_per_rad` | s/rad |  | 0.01 | rel 0.5 | rear coupling (lsd): torque-sensitive part |
| `brakes.front_nm` | N m | yes |  | rel 0.1 | max brake torque per front wheel |
| `brakes.rear_nm` | N m | yes |  | rel 0.1 | max brake torque per rear wheel |
| `steering.max_wheel_angle_deg` | deg | yes |  | abs 0.3 | mean front road-wheel angle at full command |
| `steering.ratio` | - |  |  | rel 0.05 | hand-wheel / road-wheel ratio (information) |
| `steering.ackermann_pct` | % |  | 0.0 | abs 40.0 | Ackermann share at full lock (100 = ideal, 0 = parallel, < 0 = anti) |
| `steering.cubic_share` | - |  | 0.0 | abs 0.05 | non-linearity of the steering map: share of the full-lock angle in the u^3 term |
| `steering.compliance_tau_s` | s |  | 0.0 | abs 0.01 | road-wheel lag behind the rack while driving (rack / tyre compliance) |
| `simulator.frame_dt_s` | s |  | 0.0167 | abs 0.0 | control frame |
| `simulator.transport_delay_frames` | frames |  | 1 | abs 0 | command -> plant transport delay of the simulator (the actuator profile adds the car's own delays) |
| `simulator.substeps` | count |  | 5 | abs 0 | integration sub-steps per frame |
| `simulator.slip_obs_relax_m` | m |  | 0.0 | abs 0.0 | relaxation of the reported slip ratio (game telemetry); 0 = from wheel speeds |
| `simulator.obs_vy_ref_m` | m |  |  | abs 0.0 | where Obs.vy is reported, m ahead of the rear axle (default: the CG) |

## 2. 사양 → 모델 (`build`)

| 출력 | 내용 | 쓰는 곳 |
|---|---|---|
| `<name>_dyn.json` (`laplab-dynenv/2`) | 섀시(질량, lf = L(1 − 앞 하중 비율), Iz; 없으면 m·lf·lr ±25 %), 정적 하중, 준정적 하중 이동(k_ax = m h / 2L, k_ay = 롤 강성 배분 × m h / track), 다운포스(k_v2 = ½ρ·CLA × 공력 배분 / 2), 타이어(기준 하중 700 N으로 재기준, 멱법칙이라 정확), 조향 지도(전체 조향의 평균 바퀴각, Ackermann %로 안·바깥 차이, 3차 비선형, 컴플라이언스), 파워트레인 표(스로틀 × 속도: 모터 곡선 × 기어비 × 효율 × 개수, 스로틀 0 행은 코스트·회생, 모터 최고 회전수 너머 0), 바퀴 관성(+ 회전자 × 기어비²), 커플링, 출력 한계(축전지 × 효율), 브레이크, 항력·구름 저항, 시뮬레이터 인터페이스 | DynEnv, bench/robust, gapeval, dynfit 초기값 |
| `<name>_profile.json` (`laplab-vehicle-profile/1`) | 액추에이터(정규화 단위)와 `dr` | `act_profile=`(docs/14), MPC `set_actuator`, trim slew, 정책 DR |
| `<name>_mpc.json` (`laplab-mpc-config/1`) | MPC가 증류할 모델 경로(`LAPLAB_MPC_MODEL`), 차체 치수(코리도 여유 = 반폭 + 콘 반경 + 여유), 기준 상태별 `mpc_limits`(ddelta_max, dfx_max, 지연 프레임), 후보 파라미터 `mpc_ddelta_max`·`mpc_dfx_max`; `--fit-st`면 단일 궤도 증류 결과 | MPC(A4) |
| `<name>_sensors.json` (`laplab-sensor-fragment/1`) | 프리셋의 `vehicle`(휠베이스, 트랙, 질량, 최대 조향, 반폭·앞뒤 길이) + `sensors` + 장착 불확실성 DR | `bridge/presets/<car>.json`, P1 |
| `<name>_build.json` | 기본값을 쓴 항목, DR 범위, dynfit 사전값 | 검토 |

- 파워트레인 표는 차체 속도의 함수입니다(DynEnv 구조). 그래서 견인 제어 없이 풀 스로틀이면 바퀴가 모터 최고 회전수를 넘어 헛돌 수 있습니다(모터 회전수 한계가 바퀴 속도에 걸리지 않음). 드라이버의 발진 제어가 이를 막고, 평가(`spec_eval.accel_time`)도 슬립 제한 발진을 씁니다.
- 속도 그립(`mu_y_v2`)과 잔차는 0/없음입니다. 데이터로만 생기는 항입니다.
- 플랜트 액추에이터 블록은 모델에 넣지 않습니다. 실차 액추에이터는 `act_profile` 래퍼로 한 번만 지납니다(docs/14 §4.1 중복 적용 금지).

## 3. 불확실성 → DR

- `dr_ranges(spec)`: DR이 뽑는 모든 항목의 (공칭, lo, hi, 단위, 사양에 있었는지). 시뮬레이터 인터페이스, 기준 하중, 정수(모터 수, 기어비)는 뽑지 않습니다.
- `sample_spec(spec, rng)` → 사양 한 벌(모든 항목 균일 추첨), `dr_models(spec, n, seed, scale)` → DynEnv 모델 n개(결정적, `meta.dr_draw`에 뽑은 값). 모델 파라미터가 아니라 **사양**을 뽑아 다시 빌드하므로 물리적으로 일관됩니다(질량을 바꾸면 하중·하중 이동이 함께 바뀜).
- 정책 DR(B2)과의 연결 제안: `policy/collect.py`의 모델 키에 `spec:<사양 경로>#<k>`를 더해 `dr_models`의 k번째 모델을 쓰고, 액추에이터는 기존처럼 `actuator.sample_profile`.

## 4. 사양 + 데이터 융합: 사전 모델 → 식별 → 사후 모델

```text
사양(spec.json) ──build──> 사전 모델 + 사전 σ (prior_sigmas)
      │                         │
      │ dynfit_priors           │ DR 학습·튜닝 (docs/16 §4)
      ▼                         ▼
실차 식별 캠페인 (campaign.py, realcar 센서 모드: dynfit.py --sensors realcar)
      │
      ▼
식별 모델 + 식별 σ ──fuse──> 사후 모델 (+ coverage: 식별값이 사양 DR 안인가)
```

- `dynfit_priors(spec)`: 오늘 dynfit·realcar가 받는 형식 그대로입니다. `init`은 `acdata.priors` 형식(기준 하중 700 N의 마찰, 하중 지수, 피크 슬립각, Iz, relaxation), `realcar_args`는 realcar.fit이 쓰는 기하(휠베이스, 트랙)와 **사전값**(CG 높이, 롤 강성 배분: 하중 센서가 없어 하중 이동은 관측되지 않으므로 사양이 유일한 출처), `design`은 realcar가 "설계값"으로 받는 바퀴 관성·LSD·브레이크 비, `sigma`는 각 항목의 1σ.
- `fuse(prior_model, prior_sigma, ident_model, ident_sigma_rel)`: 항목마다 독립 정규분포의 정밀도 가중 평균. 식별 σ는 지금 가정값(`IDENT_SIGMA_REL`; 실제로는 캠페인 반복 산포·부트스트랩으로 바꿀 것)입니다. **사전-데이터 충돌 규칙**: |식별 − 사전| > 3·√(σp² + σi²)이면 사전이 틀린 것으로 보고 버리고(사후 = 식별값) 표시합니다. 이 규칙이 없으면 틀린 사전(데이터 시트 마찰)이 식별값을 6–13 % 끌어당겼습니다(§5).
- `coverage(spec, ident_model)`: z = (식별 − 사전)/σp, |z| ≤ 2면 사양 DR 안. 밖이면 그 항목의 불확실성을 넓히고 DR 학습·튜닝을 다시 해야 합니다.
- **C2에 제안하는 인터페이스**(dynfit 쪽, 아직 없음): `dynfit.py --prior-spec <spec.json>`이 `dynfit_priors`를 읽어 (1) 초기값, (2) realcar의 CG 높이·롤 배분·설계값을 사양에서, (3) 손실에 사전 벌점 Σ((θ − θp)/σp)²을 더함(rollout 손실과 같은 척도로 가중; 충돌 규칙은 맞춘 뒤 `fuse`로 확인). (3)은 식별성이 약한 항목(공간이 좁아 큰 원을 못 도는 주차장의 다운포스·속도 그립, 짧은 차선의 항력)에서 의미가 큽니다.

## 5. 대리 사양으로 검증: 사양만으로 만든 모델 vs 게임·식별 모델 (2026-12-03)

**방법.** AC 차 `ucm_2016`의 평문 데이터 폴더를 팀의 "CAD·데이터 시트"로 보고 `vehicle_spec.py from-ac`로 대리 사양을 만들었습니다(질량, 하중 배분, CG 높이(BASEY + 반경), Iz(INERTIA 상자 공식, ±20 %), 트랙, 타이어 시트값(기준 마찰, FZ0, 하중 지수, 한계 슬립각, relaxation, 반경, 바퀴 관성), 스프링·ARB의 롤 강성 배분, 윙 CLA·CDA·배분, ERS 모터 토크 곡선과 코스트 곡선, 브레이크, 최대 조향각). 파일에 없는 것(피크 슬립비, MF 형상 C·E, Ackermann, 조향 컴플라이언스, LSD 계수, 구름 저항)은 스키마 기본값입니다. 대리 사양과 결과는 `bridge/recordings/vehicle_spec/`에만 있고(git 제외), 여기에는 상대 오차만 씁니다. 비교 대상: 게임(gapeval 세션, `sysid_map1` 원선회, v3의 hold-out npz 두 개)과 식별 모델 v2·v3.

**파라미터 (사양 모델 − v3, v3 대비 %).** 질량 0, lf +2.2, Iz −3.0, 정적 하중 ±1.5 이내, 브레이크 +1 이내, 최대 구동 토크 앞 +1.6·뒤 −1.9, 최대 조향각 +0.2, 다운포스 합 +3.5(앞 비율 +53), 항력 +12.5. **타이어 마찰 μy +37(앞)·+40(뒤), μx +26·+38**, 피크 슬립각 −6, 피크 슬립비 −15(기본값), 하중 이동 k_ax +15·k_ay 앞 +7·뒤 +16(CG 높이·롤 배분 계산), 바퀴 관성 앞 +29·뒤 −47(모터 관성 반영 방식), relaxation +48(v2 대비 −57: 식별값 자체가 v2→v3에서 크게 움직임).

**지표.**

| 모델 | 한계 ay 오차 8 / 12 / 20 / 35 m (m/s²) | hold-out 2초 위치 오차 중앙값 전체 / skidpad / 발진 / 기동 (m) | Skidpad 랩 오차 중앙값 | Accel 랩 오차 | Skidpad Spearman / A·B·C 순위 | Endurance 같은 자리 DNF |
|---|---|---|---:|---:|---|---|
| 사양 모델 (파일값 그대로) | **+4.36 / +4.73 / +5.71 / +7.11** (게임 대비 +31 – +38 %) | **4.54** / 4.78 / 4.92 / 2.68 | −0.49 s | −1.05 s | 0.33 / 반대(τ −1) | 1/3 (무효) |
| 사양 모델 + 마찰 경험칙 `surface_mu_scale` 0.7 | −0.69 / −1.35 / −1.19 / −0.99 (−5 – −9 %) | 1.50 / 1.51 / 4.86 / 1.42 | | | | |
| v3 (식별) | +0.08 / −0.09 / −0.06 / +0.06 | 0.41 / 0.43 / 0.66 / 0.39 | (v2 −0.035 s) | (v2 −0.02 s) | 0.75 / 맞음 | 3/3 |
| v2 (식별) | +0.05 / −0.07 / −0.08 / +0.05 | 0.36 / 0.36 / 0.49 / 0.43 | −0.035 s | −0.021 s | 0.75 / 맞음 | 3/3 |

(랩 오차 = 모델 − 게임, gapeval 같은 세션. 사양 모델은 모든 종목에서 게임보다 빠름: 발진 −0.51 s, endurance −0.34 s. Skidpad 앞바퀴 최대 슬립각은 게임 8.3°에 대해 5.3°: 그립이 남아 슬립을 덜 씀.)

**갭의 원인 (블록 치환: 사양 모델의 한 블록을 v3의 것으로 바꿨을 때 줄어드는 갭; 갭 = 평균 |한계 ay 오차| + 2초 위치 오차, 사양 10.0 → v3 0.48).**

| 바꾼 블록 | 갭 | 닫힌 비율 | 한계 ay 오차 평균 | 2초 전체 (m) | 가속 75 m (s) |
|---|---:|---:|---:|---:|---:|
| **타이어 마찰 (μy, μx)** | 1.35 | **0.91** | −0.34 | 1.02 | 3.97 |
| 공력 (다운포스 배분, 항력, 구름) | 8.21 | 0.19 | +4.08 | 4.13 | 3.53 |
| 파워트레인 (토크 표, 관성, LSD) | 8.34 | 0.18 | +4.81 | 3.53 | 4.80 |
| 정적 하중 + lf | 9.40 | 0.06 | +5.11 | 4.29 | 3.57 |
| 조향 지도 + 컴플라이언스 | 9.90 | 0.01 | +5.65 | 4.25 | 3.57 |
| Iz, relaxation, 브레이크, 시뮬레이터 인터페이스 | ≈ 10.0 | ≤ 0.005 | | | |
| 하중 이동, 타이어 강성·형상, 속도 그립 | 10.1–10.9 | < 0 | | | |

- **day-one 갭의 90 %는 타이어 마찰 수준 하나입니다.** 파일(데이터 시트)의 기준 마찰은 게임이 실제로 내는 그립보다 26–40 % 높습니다(docs/12 §5: 타이어 온도·공기압이 이상 상태가 아님). 실차에서 같은 자리에 오는 것이 TTC 원시 계수 → 실제 노면 배율입니다.
- 마찰만 바꾸면 나머지 갭은 2초 1.0 m(v3의 2.5배)·한계 ay −0.3 m/s²입니다. 다음은 공력(다운포스 앞 비율: 윙 위치만으로 계산한 배분이 게임의 하중 회귀와 다름)과 파워트레인(가속 75 m: 사양 3.57 s → 토크 표 치환 4.80 s, v3 5.0 s; ERS 제어기 표가 속도에 따라 토크를 줄이는 것이 사양에 없음 — 실차에서는 인버터의 출력·전류 한계 곡선에 해당하므로 사양에 꼭 넣어야 함).
- 하중 이동·형상·속도 그립을 v3 값으로 바꾸면 **오히려 나빠집니다**: 식별값은 마찰이 낮은 모델 안에서 서로 맞춰진 값이라, 사양의 높은 마찰과 섞으면 어긋납니다. 블록 단위로 섞어 쓰지 말고 사양 → 식별 → `fuse`로 전체를 갱신해야 하는 이유입니다.
- **마찰 경험칙(0.7, 데이터로 맞춘 값 아님)을 넣은 사양**의 갭은 2.56(파일값 그대로 10.0, v3 0.48)이고, 블록 치환으로 본 나머지 원인은 타이어 마찰 0.58(0.7은 조금 과함: 한계 ay −5 – −9 %), 파워트레인 0.31(가속 75 m 사양 4.22 s, 치환 4.88 s, v3 5.0 s), 속도 그립 0.29(게임 타이어 가열의 대리 변수; 실차에서는 온도), 조향·타이어 형상 0.02–0.03입니다. 공력(−0.74)·정적 하중(−0.25) 치환은 다시 나빠집니다(앞 항목과 같은 이유). 발진 구간 2초 오차(4.9 m)는 두 사양 모두 같고 파워트레인 치환으로만 줄어듭니다(ERS 제어기의 토크 감액).
- 포함 검사(`coverage`): 마찰 4개(z −4.2 – −5.7)와 lf(z −2.3)가 사양 DR 밖입니다. 기본 마찰 불확실성 ±10 %는 너무 좁습니다(§7).
- 융합(`fuse`, 충돌 규칙 없이): 마찰의 사후값이 식별값보다 6–13 % 높게 끌려갔습니다(사전 가중 0.16–0.39). 충돌 규칙으로 마찰 4개가 충돌로 표시되고 식별값이 그대로 사후값이 됩니다. 그 밖의 항목은 사후값이 식별값과 1 % 안(lf +1.1, Iz −0.8; 피크 슬립각 −3.4, 항력 +5.5, relaxation +15는 식별 σ를 크게 가정한 항목).

## 6. 민감도 (항목별 범위 끝)

`spec_eval.py --sens`: 대리 사양의 DR 항목 58개(치수 제외)를 하나씩 범위 양 끝(lo, hi)으로 바꿔 다시 빌드하고, 한계 ay 평균 오차(8·35 m), hold-out 2초 위치 오차(시작점 300개), 가속 75 m의 변화 |hi − lo|를 봅니다. 기준은 §5의 파일값 사양(그립이 높은 쪽)이라 크기는 그 근처의 기울기입니다. 범위는 사양의 불확실성(없으면 스키마 기본값)입니다.

| 순위 | 항목 | 범위 | Δ 한계 ay 평균 (m/s²) | Δ 2초 (m) | Δ 가속 (s) |
|---:|---|---|---:|---:|---:|
| 1 | 앞 타이어 마찰(`surface_mu_scale` / `mu_y_peak`) | ±10 % (기본) | 3.0 | 2.8 | 0.07 |
| 2 | 앞 타이어 피크 슬립각 | ±20 % | 1.4 | 1.8 | 0 |
| 3 | 롤 강성 앞 배분 | ±0.1 (기본) | 1.8 | 1.1 | 0 |
| 4 | 뒤 타이어 마찰 | ±10 % | 0.5 | 0.9 | 0 |
| 5 | 앞 하중 감도 지수(횡) | ±0.08 | 0.6 | 0.8 | 0 |
| 6 | 뒤 피크 슬립각 | ±20 % | 0.03 | 1.0 | 0 |
| 7 | 앞 MF 형상 C_y | ±0.12 (기본) | 0.7 | 0.6 | 0 |
| 8 | 조향 지도 3차 항 | ±0.05 (기본) | 0.4 | 0.7 | 0 |
| 9 | 공력 앞 배분 / CLA | ±0.08 / ±20 % | 0.4 / 0.6 | 0.4 / 0.3 | 0 |
| 10 | CG 높이 | ±0.02 m | 0.3 | 0.4 | 0 |
| 11 | Iz | ±20 % | 0.6 | 0.14 | 0 |
| 12 | LSD 점성 | ±50 % (기본) | 0.2 | 0.3 | 0 |
| | 질량 / 하중 배분 / 최대 조향각 | ±2 % / ±0.01 / ±0.3° | 0.3 | 0.15–0.3 | 0.05 |
| | 토크 배율, 효율, 항력, 브레이크, relaxation, 바퀴 관성·반경, 회생, 트랙, 휠베이스, 컴플라이언스, 피크 슬립비 | | ≤ 0.1 | ≤ 0.11 | ≤ 0.08 |

- **앞 타이어가 지배합니다**(이 차는 앞이 먼저 포화되는 언더스티어 차). 앞 마찰, 앞 피크 슬립각(코너링 강성), 앞 하중 감도, 앞 형상 계수가 상위입니다. 같은 범위의 뒤 타이어 항목은 한계 ay에 거의 영향이 없고 과도 응답(2초 오차)에만 남습니다.
- 그다음이 **하중 이동 배분**(롤 강성 앞 배분, CG 높이): 앞뒤 축의 유효 마찰을 바꿉니다. CAD의 스프링·ARB·롤 센터에서 계산해 ±0.05 안으로 주는 것이 값어치가 큽니다.
- 기본값으로 둔 항목 중 영향이 큰 것: 롤 강성 배분, 형상 C_y, 조향 지도 비선형(정적 점검에서 조향각 5점만 재면 없앨 수 있음), LSD. 나머지 기본값(피크 슬립비, 컴플라이언스, 구름 저항)은 무시해도 됩니다.
- 가속은 토크 배율·효율·마찰에 0.05–0.08 s씩만 반응합니다. §5의 가속 갭(1 s 이상)은 범위 안 불확실성이 아니라 **사양에 없는 항목**(ERS 제어기 토크 감액)이었습니다. 민감도는 "사양에 있는 값이 틀렸을 때"만 보고, 빠진 항목은 블록 치환(§5)으로만 드러납니다.
- 측정 우선순위(실차 사양 작성 시): ① 타이어 마찰·코너링 강성(가능하면 실제 노면 원선회로) ② 롤 강성 배분·CG 높이 ③ 인버터 토크·출력 한계 곡선 ④ 조향 지도(5점) ⑤ Iz·공력 배분. 질량·하중 배분·브레이크·최대 토크는 이미 충분히 정확합니다.

## 7. 실차의 day-one 갭 (기대값)과 사양 작성 지침

- **기대 크기**: 데이터 시트 그대로의 사양 모델은 한계 횡가속을 30–40 % 높게, 2초 개루프 위치 오차를 식별 모델의 약 10배(4.5 m)로, 랩 시간을 0.3–1 s 빠르게 예측합니다. 제어기 순위(A·B·C 세트)도 뒤집힙니다. 즉 **사양 모델은 한계 주행 튜닝에 쓸 수 없고**, 구조·한계 아래 거동·DR 중심을 잡는 데 씁니다. 실차 첫 주의 식별 캠페인(docs/16 §5 단계 2)이 필수입니다.
- **마찰 사전을 넓게**: `surface_mu_scale`은 0.7 ± 0.15 정도로 시작합니다(마찰 시트값이 실제보다 높다는 쪽으로 치우친 사전). §5의 충돌 규칙은 사전이 틀려도 식별값을 보호하지만, DR 포락선(정책 학습·강건 튜닝)은 사전 범위가 실제를 덮어야 의미가 있습니다. 첫 주행 세션마다 원선회 한계 한 번으로 마찰 수준을 확인합니다.
- **토크 한계 곡선**: 모터 토크 곡선만이 아니라 인버터·축전지의 출력·전류 한계(속도에 따른 감액)를 사양에 넣습니다(`power_limit_kw`, 곡선 자체). 가속 갭의 두 번째 원인이었습니다.
- **공력 배분**: 풍동·CFD 값이 없으면 `balance_front` 불확실성을 ±0.1 이상으로. 정적 윙 위치 계산은 게임의 하중 회귀와 크게 달랐습니다.
- **잘 맞은 것**: 질량·하중 배분·브레이크·최대 토크·조향각·Iz(상자 공식이어도 −3 %)는 사양이 그대로 쓸 만합니다(±3 % 안). 이 값들은 정적 점검(docs/16 §5 단계 0)으로 확정하면 됩니다.

## 8. (계획) 우리 차의 AC 모드

목적: 게임 안에서 우리 차의 모양(코리도·콘 충돌), 센서 시야(카메라·LiDAR 장착 높이와 가림), 물리(대략)를 시험합니다. 구현은 하지 않았고, 계획과 필요한 도구만 적습니다.

1. **물리 파일(사양 → `data/*.ini`, 로컬 전용).** `vehicle_spec`에 `to_ac`(제안)를 두어 사양에서 AC 평문 물리 폴더를 씁니다.
   - `car.ini`: TOTALMASS, INERTIA(상자 W·H·L를 Iz·Ix·Iy에서 역산: 세 관성 → 세 변의 제곱이 선형으로 풀림), STEER_LOCK·STEER_RATIO(최대 바퀴각·조향비).
   - `suspensions.ini`: WHEELBASE, CG_LOCATION(앞 하중 비율), TRACK, BASEY(CG 높이 − 타이어 반경), 스프링·ARB(롤 강성 배분과 승차 주파수에서), 하드포인트(CAD의 서스펜션 기하, Ackermann·롤 센터가 여기서 나옴).
   - `tyres.ini`: DY_REF·DX_REF(사양 마찰 / surface_mu_scale을 어떻게 둘지 결정 필요), FZ0, LS_EXPY/X, FRICTION_LIMIT_ANGLE(피크 슬립각), RELAXATION_LENGTH, RADIUS, ANGULAR_INERTIA, 온도 곡선은 평탄(식별 세션 간 그립 변화를 없애려고).
   - `drivetrain.ini`·`engine.ini`·`ers.ini`: 기어 1, 모터 곡선을 ERS 토크 곡선으로(앞·뒤), 회생 곡선, 출력 한계(ERS 제어기 표). 4WD 허브 모터의 좌우 독립 토크는 AC에서 근사(차동 잠금 0 또는 CSP 확장 필요 여부 확인).
   - `brakes.ini`, `aero.ini`(CLA·CDA·배분을 앞·뒤 윙 두 장으로: 위치는 배분이 맞도록), `colliders.ini`(사양 치수).
   - 검증: 만든 모드로 식별 캠페인(docs/13)을 돌려 DynEnv를 맞추고 사양 모델과 비교 → AC 타이어 모델이 사양을 얼마나 바꾸는지(§5의 마찰 차이)를 우리 차로 다시 잼.
2. **3D 모델(CAD → kn5).** STEP/IGES → Blender(메시 정리·감축, LOD 3단, 텍스처) → FBX → Kunos SDK **ksEditor**로 kn5. AC가 요구하는 노드 이름(바퀴 `WHEEL_LF/RF/LR/RR`, 서스펜션·허브, 조향 휠 `STEER_HR/LR`, 충돌체), `ui/ui_car.json`, CSP `ext_config.ini`(선택). 센서 박스(LiDAR, 카메라, GNSS 안테나)를 CAD 위치 그대로 넣어 가림까지 재현.
3. **센서 프리셋.** `vehicle_spec.sensor_fragment`가 프리셋의 `vehicle`·`sensors`를 사양에서 씁니다. 실제 렌즈의 FOV·해상도는 맞추고, 왜곡은 지금 relay에서 모델링하지 않음(필요하면 후처리).
4. **도구.** Blender, CAD 내보내기, Kunos ksEditor, Content Manager(우리 모드의 패킹만; 다른 모드의 data.acd는 읽거나 풀지 않음), CSP.
5. **데이터 정책.** 모드의 물리 파일과 메시는 팀 자산이므로 팀이 승인하기 전에는 공개 저장소에 넣지 않습니다(`bridge/recordings/` 또는 별도 비공개 저장소). 다른 차 모드의 값을 가져다 쓰지 않습니다.

## 9. 팀용 사양 양식과 한 번에 스택 만들기 (`pixi run spec-stack`)

양식: [`docs/profiles/fs_spec_template.json`](profiles/fs_spec_template.json)(구조는 대리 사양과 같고 값이 모두 비어 있음). 채운 사본은 팀 데이터입니다. `data/specs/<차>.json`(git 제외)에 두고 커밋하지 않습니다.

```powershell
copy docs\profiles\fs_spec_template.json data\specs\our_car.json   # 채우기: 빈 값(null)을 넣거나, 모르면 키를 지움
pixi run spec-stack data\specs\our_car.json                        # -> data\spec_stack\our_car\report.md
```

- 빈 값은 검증에서 `<항목>: empty [단위]`로 다 나옵니다. 모르는 선택 항목은 키를 지우면 스키마 기본값과 더 넓은 기본 불확실성이 쓰이고 `_build.json`의 `defaults_used`에 남습니다.
- 숫자마다 `{"value": x, "unc": {"abs": a} | {"rel": r} | {"range": [lo, hi]}, "source": "cad|datasheet|measured|estimate"}`로 불확실성과 출처를 적습니다. 불확실성이 DR 범위가 되므로, 모르는 값을 좁게 적으면 DR이 실제를 덮지 못합니다(§7).
- `spec-stack`이 만드는 것: DynEnv 모델, 사양 DR 모델 집합(`--dr`, 기본 8개), MPC 설정(`make(model=)`, 액추에이터 변화율 한계), 액추에이터 프로필, 센서 프리셋 조각(`steer_lock_deg` 포함). 그다음 DynEnv에서 명목 + DR 모델마다 Accel(`accel_std`)과 Skidpad(`skidpad_std`, KSAE)를 MPC(그립 저장소, 여유 k = 1.5)로 `--runs`회(기본 2) 돌려 DNF·콘·기록 분산을 보고합니다. 합격 기준은 DNF 0, 콘 0입니다. 학습된 정책은 차마다 다시 배워야 하므로 재학습 절차와 예상 시간만 보고서에 씁니다(학습은 하지 않음).
- 작업자: `--workers`(최대 8, 게임 락이 있으면 4), 낮은 우선순위.

우선순위는 §6의 민감도 순서입니다. "높음" 항목은 범위를 좁히는 것이 값어치가 큽니다(측정 시간을 먼저 씀).

| 우선 | 항목 (키) | 단위 | 재는 방법 |
|---|---|---|---|
| 높음 1 | 앞 타이어 마찰 `tyres.front.mu_y_peak`·`mu_x_peak`(또는 `mf`의 PDY1/PDX1) + `surface_mu_scale` | - | TTC 등 시험대 자료 × 노면 배율(0.6–0.7에서 시작, ±0.15). 가능하면 실제 노면에서 일정 반경 원선회 한계 횡가속으로 확인 |
| 높음 2 | 앞 피크 슬립각 `alpha_peak_deg` 또는 코너링 강성 `cornering_stiffness_n_per_rad` | deg / N/rad | 타이어 자료(기준 하중 `fz_ref_n`에서). 없으면 ±20 % |
| 높음 3 | 롤 강성 앞 배분 `suspension.roll_stiffness_front_share` | - | CAD의 스프링·ARB 강성, 모션비, 롤 센터에서 계산(±0.05 안으로) |
| 높음 4 | 뒤 타이어 마찰, 하중 감도 `load_sens_exp_y/x` | - | 앞과 같은 자료. 하중 감도는 두 하중 이상에서의 마찰로 |
| 높음 5 | CG 높이 `chassis.cg_height_m` | m | 기울임 시험(한 축을 들어 올려 축중 변화) 또는 CAD |
| 중간 | 모터 토크 곡선 `powertrain.<축>.torque_curve_rpm/nm`, `power_limit_kw`, 인버터 감액 | rpm, N m, kW | 인버터 설정값(최대 토크·전류·출력 한계)과 다이노. 곡선은 모터 축 기준, 감액까지 넣음(§7) |
| 중간 | 조향 지도 `steering.max_wheel_angle_deg`, `ackermann_pct`, `cubic_share`, `ratio` | deg, %, -, - | 정적 점검: 명령 −1, −0.5, 0, 0.5, 1에서 좌우 바퀴각(5점) |
| 중간 | 조향 액추에이터 `actuator.steer.delay_s`, `rate_max_deg_s`, `wn_rad_s`/`zeta`, `backlash_deg` | s, deg/s | 정지·저속에서 계단·사인 명령에 대한 바퀴각 응답(docs/14 식별 절차) |
| 중간 | 요 관성 `chassis.iz_kgm2` | kg m² | CAD(질량 분포 포함). 없으면 상자 공식 ±25 % |
| 중간 | 공력 `aero.cla_m2`, `cda_m2`, `balance_front` | m², - | CFD·풍동. 배분을 모르면 ±0.1 이상 |
| 낮음 | 질량·하중 배분 `chassis.mass_kg`, `front_weight_fraction` | kg, - | 코너 저울(운전자 대신 실을 장비·밸러스트 포함) |
| 낮음 | 휠베이스·트랙·치수 `chassis.*_m`, `dimensions.*` | m | 줄자·CAD (치수는 콘 충돌 판정에 씀) |
| 낮음 | 브레이크 `brakes.front_nm`, `rear_nm` | N m | 캘리퍼 피스톤 면적 × 최대 압력 × 패드 마찰 × 유효 반경 |
| 낮음 | 타이어 반경·관성 `radius_m`, `wheel_inertia_kgm2` | m, kg m² | 하중 상태 구름 반경(한 바퀴 거리 / 2π), CAD |
| 낮음 | 스로틀·브레이크 액추에이터 `actuator.throttle/brake.*` | s | 명령 → 토크 요청·브레이크 압력 응답 |
| 센서 | `sensors.imu/gnss/cameras/lidars`의 `mount_pos_base_m`·`mount_rpy_deg`, 해상도·FOV·주기 | m, deg | CAD 장착 위치(base_link = 뒤 차축 중심 아래 지면점, FLU). 장착 불확실성 `mount_unc_m`·`mount_unc_deg`는 콘 검출기 외부 파라미터 DR |

- 단위 실수(질량을 g로, 각도를 rad로, 비율을 %로)는 검증기가 범위로 잡습니다.
- 계측 순서 권장: 정적 점검 하루(저울·치수·조향 5점·CG 기울임) → 액추에이터 식별 → 원선회 한계(마찰 수준) → 나머지. 실차 첫 주의 식별 캠페인(docs/16 §5)이 사양 모델을 대신합니다.

결과(2026-12-04, 대리 사양 `fs_spec_example`, 지어낸 값): 명목 + DR 8개 × 2회, 작업자 4개에서 약 8분 걸렸습니다. Accel 18회와 Skidpad(KSAE) 18회 모두 DNF 0, 콘 0으로 합격했습니다. Accel은 평균 5.95 s(범위 0.05 s, 표준편차 0.014 s), Skidpad 네 바퀴는 평균 32.70 s(범위 0.50 s, 표준편차 0.13 s)였습니다. 그립 저장소는 두 번째 실행을 바꾸지 못했습니다. 여유 k = 1.5와 사전 σ 0.2 아래에서는 MPC가 마찰 한계 근처까지 가지 않아서, 사후 μ̂가 1.0에 머물고 σ만 조금 줄었습니다. 실차에서 첫 세션의 마찰을 배우려면 원선회 한계 주행(§7)이 따로 필요합니다.
