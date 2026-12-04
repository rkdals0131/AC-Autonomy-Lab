# AC-Autonomy-Lab — Assetto Corsa Formula Student 자율주행 연구실

Assetto Corsa(CSP 0.2.11) + Windows 네이티브 **ROS 2 Jazzy (RoboStack / pixi)** 기반의 FSK(Formula Student Korea) C-포뮬러·E-포뮬러 자율주행 실험실입니다.

ETS2 랩실과 동일한 호스트 표준(`pixi` + Windows C++20 `ac_relay` + Foxglove + MCAP + `rclcpp` 비의존 알고리즘 코어)을 따르면서, **바이너리 후킹/DLL 인젝션 없이 CSP Lua 공식 API만으로 자유 센서 배치·물리 GT·제어 주입·3D 궤적 오버레이**를 구현했습니다.

## 준비물 (직접 구해서 설치)

> **게임, 차량, 트랙은 이 저장소에 들어 있지 않습니다.** 모두 다른 제작자의 것이라 각자 구해서 설치해야 합니다. 차량과 트랙은 평범한 Assetto Corsa 모드 설치입니다.

| 준비물 | 설치 방법 |
| --- | --- |
| Assetto Corsa (Steam) + [Custom Shaders Patch](https://acstuff.club/patch/) 0.2.11 이상 + [Content Manager](https://acstuff.club/app/) | 각 배포처 안내대로 설치 |
| 포뮬러 스튜던트 차량 모드 (`m17c`, `ucm_2016`, `madformulateam_*` 등) | 배포처에서 받아 Content Manager로 설치. 제작자와 배포처는 [SOURCES.md](SOURCES.md) |
| FSK 2026 트랙 (`FSK-2026-Endurance.zip`, `FSK-2026-Skidpad.zip`) | 직접 구한 뒤 `pixi run python scripts/install_tracks.py`. 자세한 내용은 [tracks/README.md](tracks/README.md) |
| 인게임 브리지 앱 | `pixi run python scripts/install_ac_app.py` |

AC 설치 폴더는 Steam 라이브러리에서 자동으로 찾고, 못 찾으면 `--ac-root` 인자나 환경변수 `AC_ROOT`로 지정합니다.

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
| [tracks/](tracks/) | FSK 2026 코스 데이터(RTK 측량 콘 GT·중심선) 자리. 저장소에는 없고 트랙 설치 때 복사됩니다 ([tracks/README.md](tracks/README.md)) |
| [ros2/src/ac_experiments/](ros2/src/ac_experiments/) & [experiments/plans/](experiments/plans/) | 무인 System ID 실험 러너(`experiment_runner`: 리셋 폴백·기동 라이브러리·안전 감시·`runs.jsonl`)와 실험 계획 |
| [apps/supervisor/](apps/supervisor/) | 야간 수퍼바이저(`pixi run night` / `night-mock`): 프로세스 감시·재시작, 게임 생존 감시, MCAP 분할 녹화, 아침 보고서 |
| [apps/laplab/](apps/laplab/) | 자동 랩타임 튜닝(`pixi run tune` / `tune-dry`): 콘 기반 주행선(슬라럼 회피·최소 곡률), 주행기, 랩 계측·페널티, CMA-ES, reset/step 환경 |
| [docs/01_architecture_and_sensors.md](docs/01_architecture_and_sensors.md) | 아키텍처, 좌표계, ROS 2 토픽 계약, 센서 배치 수정 가이드 |
| [docs/02_unattended_experiments.md](docs/02_unattended_experiments.md) | 무인 야간 실험: 실행 방법, PC 점검, 실험 영역, 계획 형식, 게임 내 미검증 항목 |
| [docs/03_lap_time_tuning.md](docs/03_lap_time_tuning.md) | 자동 랩타임 튜닝: 실행, 에피소드·비용, 트랙 해석(방향·코리도·슬라럼), 파라미터, 한계 |
| [docs/04_benchmark_and_noise.md](docs/04_benchmark_and_noise.md) | 공통 벤치마크와 GT 노이즈: 위치추정·콘 인지 노이즈, 조건·점수, 베이스라인 결과 |
| [docs/07_state_estimation.md](docs/07_state_estimation.md) | 상태 추정과 지연 보상: 예측 모델, 예측 오차, 추정기 유무 벤치마크, 노이즈 강건 튜닝 |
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

Python 테스트(`tests/python`, pytest)는 기능 단위입니다. 느린 테스트(acados 코드 생성·컴파일, ONNX 내보내기·학습,
긴 폐루프, ROS mock bring-up)에는 `@pytest.mark.slow`가 붙어 있습니다.

```powershell
pixi run test-fast      # slow 제외, 수정하면서 돌리는 용도
pixi run test-python    # 전부 (push 전에 한 번)
```

**git worktree에서.** worktree 안에서 그냥 `pixi run`을 하면 worktree용 환경(약 13 GB)을 새로 만들고 `pixi.lock`을
고칩니다. 항상 main checkout의 manifest를 지정하고, cwd는 worktree에 둡니다. 두 태스크는 pixi가 넘겨주는 `INIT_CWD`로
시작한 checkout을 찾아 테스트하므로(`tools/run_pytest.py`) 이렇게 하면 worktree의 코드가 테스트됩니다.

```powershell
cd <repo>\data\wt\<name>
pixi run --manifest-path <repo>\pixi.toml test-fast
pixi run --manifest-path <repo>\pixi.toml python -m pytest -m "not slow" tests/python   # 같은 것, 태스크 없이
```

## Python 환경 (pixi `default` 하나)

환경은 `.pixi/envs/default` 하나뿐입니다(`.venv` 없음). 모든 Python·ROS 명령은 `pixi run ...`으로 실행합니다.

| 구성 | 내용 |
| --- | --- |
| ROS 2 Jazzy (RoboStack) | Python 3.14. RoboStack win-64의 최신 빌드가 3.14 기준이고, 3.12 빌드는 예전 스냅샷에 멈춰 있습니다 |
| 해석·최적화 | scipy, casadi (+ IPOPT), matplotlib |
| 학습 | `pytorch-gpu` 2.15 (conda-forge, CUDA 13.4 / cuDNN 9). `pixi.toml`의 `platforms`에 `cuda = "13"`을 선언합니다. NVIDIA 드라이버가 CUDA 13.x를 지원해야 합니다 |
| ONNX | `onnx`, `onnxscript`(torch 기본 exporter), PyPI `onnxruntime-gpu`(CUDA 13, env의 CUDA DLL 사용) |
| 최적 제어 | acados (아래) + `acados_template` |

**로컬 데이터는 저장소 안 `data/`(gitignore)에 있습니다.** 녹화(`data/recordings`), acados(`data/acados`), MPC 솔버 빌드 캐시(`data/build/acados`), 작업 메모(`data/notes`)가 여기 있고 절대 커밋하지 않습니다. `bridge/recordings`는 `data\recordings`를 가리키는 디렉터리 junction이라 기존 경로를 그대로 씁니다. 새 PC에서는 `cmd /c mklink /J bridge\recordings <repo>\data\recordings`로 다시 만들거나, 그냥 일반 폴더로 둬도 됩니다.

**acados**는 `<repo>\data\acados`(v0.6.1, gitignore)에 빌드하고, `third_party\acados` junction(gitignore)으로 연결합니다. `ros2/activate.bat`은 junction이 있을 때만 `ACADOS_SOURCE_DIR`와 `PATH`(`bin`, `lib`)를 설정합니다. 빌드 방법(env 안의 MSVC + Ninja, shared lib):

```powershell
git clone --recursive https://github.com/acados/acados.git <repo>\data\acados
cd <repo>\data\acados; git checkout v0.6.1; git submodule update --recursive
# MSVC는 크기 0 배열을 못 받으므로 acados/ocp_nlp/ocp_nlp_cost_common.c 294-295행의 [0]을 [1]로 고칩니다
pixi run --manifest-path <repo>\pixi.toml cmake -G Ninja -S <repo>/data/acados -B <repo>/data/acados/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DACADOS_INSTALL_DIR=<repo>/data/acados -DBLASFEO_TARGET=GENERIC -DHPIPM_TARGET=GENERIC -DACADOS_WITH_QPOASES=ON -DACADOS_WITH_DAQP=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5
pixi run --manifest-path <repo>\pixi.toml cmake --build <repo>/data/acados/build -j2
pixi run --manifest-path <repo>\pixi.toml cmake --install <repo>/data/acados/build
cmd /c mklink /J <repo>\third_party\acados <repo>\data\acados
```

경로는 슬래시(`D:/...`)로 써야 합니다(백슬래시는 cmake 설치 스크립트에서 깨집니다). DAQP는 GCC 전용 플래그 때문에 MSVC에서 빌드되지 않습니다. `t_renderer.exe`(템플릿 렌더러)는 처음 쓸 때 `acados/bin`에 자동으로 받아집니다. Python에서 솔버를 만들 때는 `ocp_get_default_cmake_builder()`의 `generator`를 `"Ninja"`로 바꿔 넘깁니다(기본값은 VS 2017 생성기). acados가 없는 PC에서는 `pixi.toml`의 `acados_template` 줄을 주석 처리해야 `pixi install`이 됩니다.

**확인:** `pixi run check-env`는 CUDA torch(GPU 행렬곱), ONNX export와 onnxruntime(CUDA·CPU) 추론, acados 기구학 자전거 OCP(코드 생성 → MSVC 컴파일 → SQP+HPIPM 풀이)를 차례로 점검하고 `check-env: all OK`를 출력합니다([tools/check_env.py](tools/check_env.py)). 생성 파일은 임시 폴더에만 씁니다. torch의 ONNX exporter는 `verbose=False`로 호출하세요. 기본 출력의 이모지 때문에 cp949 콘솔에서 오류가 납니다.
