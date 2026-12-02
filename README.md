# AC-Autonomy-Lab — Assetto Corsa Formula Student 자율주행 연구실

Assetto Corsa(CSP 0.2.11) + Windows 네이티브 **ROS 2 Jazzy (RoboStack / pixi)** 기반의 FSK(Formula Student Korea) C-포뮬러·E-포뮬러 자율주행 실험실입니다.

ETS2 랩실과 동일한 호스트 표준(`pixi` + Windows C++20 `ac_relay` + Foxglove + MCAP + `rclcpp` 비의존 알고리즘 코어)을 따르면서, **바이너리 후킹/DLL 인젝션 없이 CSP Lua 공식 API만으로 자유 센서 배치·물리 GT·제어 주입·3D 궤적 오버레이**를 구현했습니다.

## 빠른 실행

1. Content Manager에서 차량(`m17c`, `ucm_2016`, `madformulateam_mftc3` 등)과 트랙(`FSK 2026 Endurance` 또는 `FSK 2026 Skidpad`)을 선택해 주행을 시작합니다.
   - 인게임 CSP Lua 브리지(`apps/lua/ac_autonomy_bridge`)는 `LAZY = NONE`으로 설정되어 주행 시작과 동시에 자동 실행됩니다. (앱 바의 **AC Autonomy Lab** 창으로 상태 확인 및 F5 궤도 카메라에서 3D 센서 배치 확인 가능)
2. [apps/launch.cmd](apps/launch.cmd)를 실행하고 **Start Stack**을 누릅니다.
   - Steam/AC 없이 테스트하려면 런처에서 **Offline Mock AC Simulator**를 체크하거나 `apps\launch.cmd --headless --mock --driver --auto-arm`으로 바로 검증할 수 있습니다.
3. Foxglove Studio에서 `ws://127.0.0.1:8765`에 연결하고 [bridge/config/foxglove-fsk-sensors.json](bridge/config/foxglove-fsk-sensors.json) 레이아웃을 Import합니다.

## 주요 구성

| 위치 | 역할 |
| --- | --- |
| [ac_app/ac_autonomy_bridge/](ac_app/ac_autonomy_bridge/) | 무후킹 CSP Lua 브리지 앱 (`LAZY=NONE`, 공유메모리, `ac.GeometryShot` RGB+Depth 공유 핸들, `ac.overrideCarControls(0)` + 200ms 워치독/F11 패닉, `draw3D` 센서·궤적 오버레이) |
| [bridge/presets/](bridge/presets/) | 차량별 자유 센서 배치 프리셋 (`fsk_e_m17c.json`, `fsk_e_ucm2016.json`, `fsk_c_mftc3.json`, `default.json`) — JSON만 수정하면 IMU/GNSS 레버암·카메라·LiDAR 장착 위치가 실시간 반영 |
| [bridge/common/](bridge/common/) & [bridge/core/](bridge/core/) | `rclcpp` 비의존 C++20 코어: 공유메모리 ABI, AC↔ENU 좌표계, IMU 레버암·RTK GNSS·휠 오도메트리·가상 콘 검출기, Depth→3D LiDAR 언프로젝션, Pure Pursuit+Stanley 경로 추종 제어기 |
| [bridge/windows/](bridge/windows/) & [ros2/src/ac_relay/](ros2/src/ac_relay/) | Windows C++20 ROS 2 릴레이(`ac_relay`) 및 DX11 Shared Texture / WIC JPEG 리더 |
| [ros2/src/ac_msgs/](ros2/src/ac_msgs/) | `VehicleState`, `WheelState`, `DriveCommand`, `DriveState`, `Cone`, `ConeArray`, `DriveControl.srv` |
| [ros2/src/ac_autonomy/](ros2/src/ac_autonomy/) | 기준선 경로 추종 노드(`baseline_driver_node`: `pose_source:=gnss_imu` 또는 `gt`) |
| [apps/mock_ac/](apps/mock_ac/) | 게임 없이 동일 MMF 프로토콜로 동작하는 헤드리스 동역학 시뮬레이터 |
| [tracks/](tracks/) | `FSK-2026-Endurance.json` (373콘, 870.1m), `FSK-2026-Skidpad.json` (88콘, 252.4m) RTK 측량 GT |
| [docs/01_architecture_and_sensors.md](docs/01_architecture_and_sensors.md) | 아키텍처, 좌표계, ROS 2 토픽 계약, 센서 배치 수정 가이드 |
| [docs/05_vehicles_and_tracks.md](docs/05_vehicles_and_tracks.md) | 설치된 FSK 차량 10종 제원 및 트랙 요약 |
| [docs/06_vehicle_plant_parameters.md](docs/06_vehicle_plant_parameters.md) | MPC·제어용 차량 플랜트 파라미터 상세(질량·관성모멘트·조향·기어비·타이어·브레이크·공력) |
| [research/README.md](research/README.md) | 플랜트 파라미터 추출 도구([extract_plant_params.py](research/extract_plant_params.py)), 전체 플랜트 JSON([plant_summary.json](research/vehicles/plant_summary.json)), 데이터 정책 |
| [SOURCES.md](SOURCES.md) | 게임·CSP·차량 모드·트랙 데이터의 출처와 라이선스, 저장소에 넣지 않는 것 |

## 빌드 & 테스트

```powershell
pixi install
pixi run configure
pixi run build
pixi run test
```
