# 출처와 라이선스

이 저장소는 공개를 전제로 합니다. 게임, 패치, 차량 모드, 트랙은 각 제작자의 것이므로 파일을 재배포하지 않습니다. 각자 설치해서 쓰고, 저장소에는 코드와 거기서 계산·발췌한 값만 둡니다. 원칙은 [research/README.md](research/README.md#데이터-정책)에 있습니다.

## 설치해서 쓰는 것 (저장소에 포함하지 않음)

| 대상 | 제작·배포 | 이 저장소에서 쓰는 방식 |
| --- | --- | --- |
| Assetto Corsa | Kunos Simulazioni (Steam) | 게임 본체. 실행에 필요합니다. |
| Custom Shaders Patch 0.2.11 | [acstuff.club](https://acstuff.club/patch/) | 인게임 Lua 앱의 API입니다. API는 설치된 SDK(`extension/internal/lua-sdk/`)를 읽어 확인했고, SDK 파일은 포함하지 않습니다. |
| Content Manager | [acstuff.club](https://acstuff.club/app/) | 게임 실행과 차량 unpack에 씁니다. |
| 차량 모드 10종 | 아래 표 | 파일은 포함하지 않습니다. 파생 파라미터만 [docs/06](docs/06_vehicle_plant_parameters.md), [plant_summary.json](research/vehicles/plant_summary.json), [bridge/presets](bridge/presets/)에 있습니다. |
| FSK 2026 트랙 (AC 트랙 + 코스 JSON·PNG) | luftaquila (트랙 UI 표기, 코스 데이터는 [fsk-coursekeeper](https://github.com/luftaquila/fsk-coursekeeper) 내보내기 형식) | 각자 구한 트랙 ZIP을 [scripts/install_tracks.py](scripts/install_tracks.py)로 설치합니다. AC 트랙은 게임 폴더로, 코스 JSON·PNG는 Git에서 제외된 `tracks/`로 들어갑니다. 측량 데이터는 재배포하지 않습니다. |

## 차량 모드

값은 각 차량의 `ui/ui_car.json`에서 옮겼습니다(2026-12-02 확인). 배포 조건은 각 배포처를 따릅니다.

| Car ID | 이름 | 제작 | 배포처 | 버전 |
| --- | --- | --- | --- | --- |
| `m17c` | M17c | Monash Motorsport (작성자 표기 없음) | 표기 없음 | – |
| `ucm_2016` | UCM 2016 FSAE | Gary Paterson (브랜드 UCM) | facebook.com/gpatersondesign | – |
| `madformulateam_mft01` | MAD Formula Team MFT01 | MAD Formula Team | [madformulateam.com](https://madformulateam.com) | 1.5 Final |
| `madformulateam_mft01_evo` | MAD Formula Team MFT01 EVO | MAD Formula Team | 같음 | 1.5 Final |
| `madformulateam_mft01_fsgp` | MAD Formula Team MFT01 FSGP | MAD Formula Team | 같음 | 1.5 Final |
| `madformulateam_mft02` | MAD Formula Team MFT02 | MAD Formula Team | 같음 | 1.44 Release |
| `madformulateam_mft02_evo` | MAD Formula Team MFT02 EVO | MAD Formula Team | 같음 | 1.44 Release |
| `madformulateam_mft02_hy` | MAD Formula Team MFT02 Hybrid | MAD Formula Team | 같음 | 1.44 Release |
| `madformulateam_mftc3` | MAD Formula Team MFT C3 | MAD Formula Team | 같음 | 1.9 Final |
| `madformulateam_mftc3_evo` | MAD Formula Team MFT C3 EVO | MAD Formula Team | 같음 | 1.9 Final |

팀 이름과 차량 이름은 각 소유자의 상표일 수 있습니다. 이 저장소는 해당 팀이나 제작자와 관계가 없습니다.

## 소프트웨어 의존성 (pixi로 설치, 저장소에 포함하지 않음)

| 패키지 | 라이선스 |
| --- | --- |
| ROS 2 Jazzy (RoboStack 배포) | Apache-2.0 |
| Fast DDS (`rmw_fastrtps_cpp`) | Apache-2.0 |
| `foxglove_bridge` | MIT |
| `rosbag2_storage_mcap` | Apache-2.0 |
| nlohmann/json | MIT |
