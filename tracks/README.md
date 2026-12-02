# tracks/ — FSK 2026 트랙 데이터 (저장소에 포함하지 않음)

> **트랙은 직접 구해야 합니다.** FSK 2026 트랙은 다른 제작자가 만든 Assetto Corsa 트랙 모드라서 이 저장소에 넣지 않았습니다. 다른 AC 모드처럼 배포처에서 받아 설치하세요.

이 폴더에는 트랙 ZIP에 함께 들어 있는 코스 데이터가 놓입니다. 릴레이, mock 시뮬레이터, 경로 추종기, 테스트가 이 데이터를 콘 GT와 중심선으로 씁니다.

| 파일 | 내용 |
| --- | --- |
| `FSK-2026-Endurance.json`, `FSK-2026-Skidpad.json` | RTK GPS로 측량한 콘 위치, 투영 기준점, 중심선 |
| `FSK-2026-Endurance.png`, `FSK-2026-Skidpad.png` | 코스 미리보기 |

## 설치

1. `FSK-2026-Endurance.zip`, `FSK-2026-Skidpad.zip`을 구합니다. 각 ZIP 안에는 코스 JSON, 미리보기 PNG, AC 트랙 ZIP(`<id>-track.zip`)이 들어 있습니다.
2. 설치 스크립트를 실행합니다. AC 트랙은 게임 폴더에, JSON과 PNG는 이 폴더에 복사됩니다.

```powershell
# ZIP 경로를 직접 주거나
pixi run python scripts/install_tracks.py D:\somewhere\FSK-2026-Endurance.zip D:\somewhere\FSK-2026-Skidpad.zip
# 다운로드 폴더(~/Downloads 아래)에서 찾게 합니다
pixi run python scripts/install_tracks.py
```

AC 설치 폴더는 Steam 라이브러리에서 자동으로 찾습니다. 못 찾으면 `--ac-root <assettocorsa 폴더>`나 환경변수 `AC_ROOT`로 지정하세요.

이 폴더의 파일은 `.gitignore`로 제외되어 있습니다. 데이터가 없으면 해당 테스트는 건너뛰고(`[SKIP]`), mock 시뮬레이터는 원점에서 출발합니다.
