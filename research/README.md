# Research — 차량 플랜트 파라미터 추출

이 폴더는 이 PC에 설치한 Assetto Corsa 차량의 물리 파일과 FSK 트랙 데이터를 읽기만 해서, 제어기·MPC·시뮬레이터에 쓸 플랜트 파라미터를 정리하는 곳입니다.

## 구성

| 파일/폴더 | 역할 | Git |
| --- | --- | --- |
| [extract_plant_params.py](extract_plant_params.py) | 설치된 FSK 포뮬러 10종의 언팩된 `data/` 폴더를 읽어 `vehicles/plant_summary.json`, [docs/05](../docs/05_vehicles_and_tracks.md), [docs/06](../docs/06_vehicle_plant_parameters.md)을 생성 | 포함 |
| [vehicles/plant_summary.json](vehicles/plant_summary.json) | 10종의 질량·관성·축거·CG·조향·기어비·파워트레인·브레이크·타이어·공력 파라미터(계산·발췌한 값) | 포함 |
| `extracted/` | 게임·모드에서 꺼낸 원본 파일을 둘 자리 | 제외 |
| `local/` | 공개하지 않는 개인 작업물 | 제외 |

## 데이터 정책

이 저장소는 공개를 전제로 합니다. 그래서 아래 원칙을 지킵니다.

- **원본 파일은 넣지 않습니다.** 게임과 차량 모드의 파일(`*.ini`, `*.lut`, `*.kn5`, `data.acd` 등)은 각 제작자의 저작물입니다. 필요하면 `extracted/`에 두며, 이 폴더는 Git에서 제외됩니다.
- **암호화된 아카이브를 풀지 않습니다.** `extract_plant_params.py`는 `data.acd`를 해독하지 않고, 이미 풀린 `data/` 폴더만 읽습니다. `data.acd`만 있는 차는 건너뜁니다. 차량을 풀 때는 Content Manager의 unpack 기능처럼 각자 정당하게 쓸 수 있는 방법을 쓰고, 제작자가 막아 둔 차는 풀지 않습니다. 아카이브 형식이나 키에 관한 설명도 이 저장소에 쓰지 않습니다.
- **공개하는 것은 계산·발췌한 파라미터입니다.** 질량, 축거, 조향비, 타이어 계수 같은 값과 그 출처만 문서와 JSON에 둡니다. 각 차량의 제작자와 배포처는 [SOURCES.md](../SOURCES.md)에 있습니다.
- **AC 모델의 값입니다.** 실차 측정값이 아니므로, 실차 제어에는 실차 sysid 결과를 써야 합니다.

## 다시 생성하기

설치된 차량이 모두 `data/`로 풀려 있어야 합니다. AC 폴더는 Steam 라이브러리에서 자동으로 찾고, 못 찾으면 `--ac-root`나 환경변수 `AC_ROOT`로 지정합니다. 트랙 요약은 `tracks/`에 코스 데이터가 설치되어 있을 때만 들어갑니다.

```powershell
pixi run python research/extract_plant_params.py
```
