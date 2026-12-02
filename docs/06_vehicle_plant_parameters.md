# Vehicle Dynamics & Plant Parameters

제어기(Pure Pursuit / Stanley / Dynamic Bicycle MPC / 최적 속도 프로파일러) 설계 및 시스템 식별을 위해, Assetto Corsa에 설치된 FSK 포뮬러 스튜던트 10종의 언팩 물리 파일(`car.ini`, `suspensions.ini`, `drivetrain.ini`, `engine.ini`, `power.lut`, `brakes.ini`, `tyres.ini`, `aero.ini`)에서 추출한 원본 플랜트 파라미터입니다.

> **출처와 공개 범위**: 아래 값은 이 PC에 설치한 제3자 Assetto Corsa 차량 모드의 물리 파일에서 계산·발췌한 파라미터입니다. 모드 파일 자체는 저장소에 넣지 않고, 값에 대한 권리는 각 제작자에게 있습니다(제작자와 배포처: [SOURCES.md](../SOURCES.md)). AC 모델의 값이지 실차 측정값이 아니며, 연구·교육용 참고값입니다.

- 머신 리더블 JSON: [`research/vehicles/plant_summary.json`](../research/vehicles/plant_summary.json)
- 재추출 도구: [`research/extract_plant_params.py`](../research/extract_plant_params.py) ([`research/README.md`](../research/README.md))

---

## 1. 질량·무게중심·관성모멘트 (Bicycle / 4-Wheel Dynamic Model)

Assetto Corsa는 `car.ini`의 `TOTALMASS`(운전자 포함, 연료 제외 질량 $m$)와 `INERTIA = W, H, L`(직육면체 근사 치수)로부터 관성모멘트를 계산합니다:

$$I_{\text{yaw}} = \frac{1}{12} m (W^2 + L^2), \quad I_{\text{pitch}} = \frac{1}{12} m (H^2 + L^2), \quad I_{\text{roll}} = \frac{1}{12} m (W^2 + H^2)$$

`suspensions.ini`의 `CG_LOCATION`은 **전륜 하중 배분비** $w_f$이므로, 동역학 자전거 모델의 무게중심↔전/후축 거리는 $l_f = L_{\text{wb}}(1 - w_f)$, $l_r = L_{\text{wb}} w_f$ 입니다.

| Car ID | Mass $m$ (kg) | $L_{\text{wb}}$ (m) | $l_f$ (m) | $l_r$ (m) | $h_{cg}$ (m) | Inertia Box $W,H,L$ (m) | $I_{\text{yaw}}$ (kg·m²) | Track F/R (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m17c` | 275.0 | 1.550 | 0.930 | 0.620 | 0.068 | 0.40, 0.30, 0.75 | 16.6 | 1.100 / 1.100 |
| `ucm_2016` | 288.0 | 1.550 | 0.801 | 0.749 | 0.211 | 1.37, 1.20, 2.92 | 250.2 | 1.100 / 1.100 |
| `madformulateam_mft01` | 332.0 | 1.535 | 0.844 | 0.691 | 0.209 | 1.37, 0.85, 2.92 | 288.4 | 1.170 / 1.170 |
| `madformulateam_mft01_evo` | 332.0 | 1.535 | 0.844 | 0.691 | 0.209 | 1.37, 0.85, 2.92 | 288.4 | 1.170 / 1.170 |
| `madformulateam_mft01_fsgp` | 332.0 | 1.535 | 0.844 | 0.691 | 0.209 | 1.37, 0.85, 2.92 | 288.4 | 1.170 / 1.170 |
| `madformulateam_mft02` | 307.0 | 1.545 | 0.850 | 0.695 | 0.201 | 0.73, 0.58, 2.13 | 129.7 | 1.170 / 1.170 |
| `madformulateam_mft02_evo` | 307.0 | 1.545 | 0.850 | 0.695 | 0.201 | 0.73, 0.58, 2.13 | 129.7 | 1.170 / 1.170 |
| `madformulateam_mft02_hy` | 307.0 | 1.545 | 0.850 | 0.695 | 0.201 | 0.73, 0.58, 2.13 | 129.7 | 1.170 / 1.170 |
| `madformulateam_mftc3` | 318.0 | 1.580 | 0.850 | 0.730 | 0.157 | 1.37, 1.18, 2.88 | 269.9 | 1.170 / 1.170 |
| `madformulateam_mftc3_evo` | 318.0 | 1.580 | 0.850 | 0.730 | 0.157 | 1.37, 1.18, 2.88 | 269.9 | 1.170 / 1.170 |

---

## 2. 조향 기하학 및 주의사항 (`STEER_RATIO` 부호)

- AC에서 `STEER_RATIO`가 음수인 차량(`madformulateam_mftc3`의 `-4.1` 등)은 타이로드/스티어링 랙이 킹핀 축 **뒤쪽(rear-steer)**에 배치되어 물리 조인트 변위 부호가 반전된 것입니다.
- CSP Lua의 `ac.overrideCarControls(0).steer`는 항상 정규화된 **스티어링 휠 회전**(`-1..+1`)이므로 제어기 쪽에서 부호를 뒤집을 필요는 없으며, 최대 바퀴 조향각 크기는 $|\text{STEER\_LOCK} / \text{STEER\_RATIO}|$로 계산합니다.
- 실제 제어기 정밀 캘리브레이션 시에는 `/ac/wheels/state`의 `steering_angle_rad[0..1]`(실제 전륜 휠 조향각)을 `steer_norm` 입력과 대조해 비선형 Ackermann LUT를 확인할 수 있습니다.

| Car ID | `STEER_LOCK` (°) | `STEER_RATIO` | Max Wheel Steer $\delta_{\max}$ (°) | `LINEAR_STEER_ROD_RATIO` | Camber F/R (°) |
| --- | --- | --- | --- | --- | --- |
| `m17c` | 120.0 | 5.00 | 24.00 | 0.001850 | -0.20 / -0.19 |
| `ucm_2016` | 105.0 | 4.70 | 22.34 | 0.001150 | -0.60 / -0.00 |
| `madformulateam_mft01` | 100.0 | -4.10 | 24.39 | 0.001171 | -1.70 / -0.90 |
| `madformulateam_mft01_evo` | 100.0 | -4.10 | 24.39 | 0.001171 | -1.70 / -0.90 |
| `madformulateam_mft01_fsgp` | 100.0 | -4.10 | 24.39 | 0.001171 | -1.70 / -0.90 |
| `madformulateam_mft02` | 150.0 | 4.95 | 30.30 | 0.001221 | -1.70 / -1.20 |
| `madformulateam_mft02_evo` | 150.0 | 4.95 | 30.30 | 0.001221 | -1.70 / -1.20 |
| `madformulateam_mft02_hy` | 150.0 | 4.95 | 30.30 | 0.001221 | -1.70 / -1.20 |
| `madformulateam_mftc3` | 100.0 | -4.10 | 24.39 | 0.000871 | -2.10 / -1.70 |
| `madformulateam_mftc3_evo` | 100.0 | -4.10 | 24.39 | 0.000871 | -2.10 / -1.70 |

---

## 3. 파워트레인·변속·제동 (C-Formula vs E-Formula)

| Car ID | Drive | Gears | Final | Peak Torque (`power.lut`) | Peak Power | RPM Min / Limiter | Auto-Shift Up / Down | Brake Max (Nm) | Front Bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m17c` | `RWD` | 6 | 2.194 | 59.7 Nm @6000 | 43.2 kW | 2800 / 9500 | - / - | 375 | 0.57 |
| `ucm_2016` | `RWD+ERS` | 1 | 1.000 | 10.0 Nm @0 | 0.0 kW | 1 / 1818 | 0 / 20 | 650 | 0.78 |
| `madformulateam_mft01` | `RWD` | 6 | 2.971 | 53.0 Nm @6400 | 46.1 kW | 3600 / 11600 | 10800 / 6000 | 682 | 0.55 |
| `madformulateam_mft01_evo` | `RWD` | 6 | 2.821 | 65.0 Nm @10000 | 81.2 kW | 3600 / 14000 | 10800 / 6000 | 692 | 0.55 |
| `madformulateam_mft01_fsgp` | `RWD` | 6 | 3.571 | 65.0 Nm @10000 | 81.2 kW | 3600 / 14000 | 10800 / 6000 | 682 | 0.55 |
| `madformulateam_mft02` | `RWD` | 6 | 3.636 | 53.0 Nm @6400 | 46.1 kW | 3600 / 11600 | 10800 / 6000 | 801 | 0.66 |
| `madformulateam_mft02_evo` | `RWD` | 6 | 3.347 | 65.0 Nm @10000 | 81.2 kW | 3600 / 14000 | 10800 / 6000 | 801 | 0.66 |
| `madformulateam_mft02_hy` | `RWD+ERS` | 6 | 3.636 | 53.0 Nm @6400 | 46.1 kW | 3600 / 11600 | 10800 / 6000 | 801 | 0.66 |
| `madformulateam_mftc3` | `RWD` | 6 | 3.640 | 53.0 Nm @6400 | 46.1 kW | 4000 / 11600 | 10800 / 6000 | 606 | 0.68 |
| `madformulateam_mftc3_evo` | `RWD` | 6 | 3.210 | 65.0 Nm @10000 | 81.2 kW | 4000 / 14000 | 10800 / 6000 | 606 | 0.65 |

### 차종별 기어비 상세

- **`m17c`**: `GEARS=[2.500, 1.755, 1.330, 1.095, 0.957, 0.870]`, `FINAL=2.194`, `DIFF(P/C/Pre)=1.00 / 1.00 / 103 Nm`
- **`ucm_2016`**: `GEARS=[1.000]`, `FINAL=1.000`, `DIFF(P/C/Pre)=0.25 / 0.25 / 0 Nm`
- **`madformulateam_mft01`**: `GEARS=[4.556, 3.758, 3.001, 2.589, 2.319, 1.971]`, `FINAL=2.971`, `DIFF(P/C/Pre)=0.51 / 0.29 / 30 Nm`
- **`madformulateam_mft01_evo`**: `GEARS=[4.556, 3.758, 3.001, 2.589, 2.319, 1.921]`, `FINAL=2.821`, `DIFF(P/C/Pre)=0.51 / 0.29 / 30 Nm`
- **`madformulateam_mft01_fsgp`**: `GEARS=[4.556, 3.758, 3.001, 2.589, 2.319, 1.971]`, `FINAL=3.571`, `DIFF(P/C/Pre)=0.51 / 0.29 / 30 Nm`
- **`madformulateam_mft02`**: `GEARS=[4.556, 3.758, 3.001, 2.589, 2.319, 2.000]`, `FINAL=3.636`, `DIFF(P/C/Pre)=0.51 / 0.29 / 25 Nm`
- **`madformulateam_mft02_evo`**: `GEARS=[4.556, 3.758, 3.001, 2.589, 2.319, 2.000]`, `FINAL=3.347`, `DIFF(P/C/Pre)=0.51 / 0.29 / 25 Nm`
- **`madformulateam_mft02_hy`**: `GEARS=[4.556, 3.758, 3.001, 2.589, 2.319, 2.000]`, `FINAL=3.636`, `DIFF(P/C/Pre)=0.51 / 0.29 / 25 Nm`
- **`madformulateam_mftc3`**: `GEARS=[5.150, 3.750, 3.000, 2.590, 2.320, 1.840]`, `FINAL=3.640`, `DIFF(P/C/Pre)=0.51 / 0.29 / 25 Nm`
- **`madformulateam_mftc3_evo`**: `GEARS=[5.150, 3.750, 3.000, 2.590, 2.320, 1.970]`, `FINAL=3.210`, `DIFF(P/C/Pre)=0.51 / 0.29 / 25 Nm`

---

## 4. 타이어 모델 (`tyres.ini` — 전/후륜)

| Car ID | Compound | Width / Radius (m) | $D_{y0}$ / $D_{x0}$ (F) | $F_{z0}$ (N) | Load Exp $L_y$ | Peak Slip F/R (°) | Relax Len (m) | Spring Rate (N/m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m17c` | Slicks Soft | 0.2100 / 0.2200 | 1.750 / 1.404 | - | - | 16.0 / 10.0 | 0.5393 | 50388 |
| `ucm_2016` | Hoosier Racing Slicks Bias | 0.1905 / 0.2324 | 1.780 / 1.654 | 1200 | 0.72 | 8.0 / 8.0 | 0.0961 | 112081 |
| `madformulateam_mft01` | Hoosier R25B | 0.1905 / 0.2286 | 1.636 / 1.706 | 1112 | 0.71 | 8.0 / 8.0 | 0.0972 | 142291 |
| `madformulateam_mft01_evo` | Hoosier R25B | 0.1905 / 0.2286 | 1.636 / 1.706 | 1112 | 0.71 | 8.0 / 8.0 | 0.0972 | 142290 |
| `madformulateam_mft01_fsgp` | Hoosier R25B | 0.1905 / 0.2286 | 1.636 / 1.706 | 1112 | 0.71 | 8.0 / 8.0 | 0.0972 | 142291 |
| `madformulateam_mft02` | Hoosier R25B | 0.1905 / 0.2286 | 1.636 / 1.706 | 1112 | 0.71 | 12.5 / 12.5 | 0.1150 | 146856 |
| `madformulateam_mft02_evo` | Hoosier R25B | 0.1905 / 0.2286 | 1.636 / 1.706 | 1112 | 0.71 | 12.5 / 12.5 | 0.1150 | 146856 |
| `madformulateam_mft02_hy` | Hoosier R25B | 0.1905 / 0.2286 | 1.636 / 1.706 | 1112 | 0.71 | 12.5 / 12.5 | 0.1150 | 146856 |
| `madformulateam_mftc3` | Hoosier R25B | 0.1905 / 0.2286 | 1.636 / 1.706 | 1112 | 0.71 | 13.0 / 8.0 | 0.0972 | 142291 |
| `madformulateam_mftc3_evo` | Hoosier R25B | 0.1905 / 0.2286 | 1.636 / 1.706 | 1112 | 0.71 | 13.0 / 8.0 | 0.0972 | 142291 |

---

## 5. 서스펜션 및 공력 요약 (`suspensions.ini`, `aero.ini`)

| Car ID | Spring Rate F/R (N/m) | ARB F/R (N/m) | Hub Mass F/R (kg) | Aero Wings | Wing Names |
| --- | --- | --- | --- | --- | --- |
| `m17c` | 30500 / 34300 | 11000 / 11000 | 14.0 / 14.0 | 5 | BODY, FRONT, REAR, DIFFUSER, REAR_MOVABLE |
| `ucm_2016` | 38800 / 57300 | 122400 / 54720 | 24.0 / 24.0 | 3 | BODY, FRONT, REAR |
| `madformulateam_mft01` | 131000 / 140000 | 7000 / 2000 | 10.8 / 11.9 | 5 | BODY, FRONT, FANS, DIFFUSER, MIRRORS |
| `madformulateam_mft01_evo` | 131000 / 140000 | 7000 / 2000 | 10.8 / 11.9 | 5 | BODY, FRONT, FANS, DIFFUSER, MIRRORS |
| `madformulateam_mft01_fsgp` | 131000 / 140000 | 7000 / 2000 | 10.8 / 11.9 | 5 | BODY, FRONT, FANS, DIFFUSER, MIRRORS |
| `madformulateam_mft02` | 47714 / 48643 | 3000 / 12000 | 10.3 / 11.4 | 6 | BODY, FW, RW, DIFFUSER, VENTURI, MIRRORS |
| `madformulateam_mft02_evo` | 47714 / 48643 | 3000 / 9000 | 10.3 / 11.4 | 6 | BODY, FW, RW, DIFFUSER, VENTURI, MIRRORS |
| `madformulateam_mft02_hy` | 47714 / 48643 | 3000 / 12000 | 10.3 / 11.4 | 6 | BODY, FW, RW, DIFFUSER, VENTURI, MIRRORS |
| `madformulateam_mftc3` | 52370 / 42570 | 17000 / 2100 | 11.3 / 12.4 | 4 | BODY, FRONT, REAR, DIFFUSER |
| `madformulateam_mftc3_evo` | 52370 / 42570 | 17000 / 2100 | 11.3 / 12.4 | 4 | BODY, FRONT, REAR, DIFFUSER |
