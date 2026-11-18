# ui

`samsung_release`의 모델을 빠르게 테스트하기 위한 CLI 기반 인터페이스입니다.
터미널 메뉴에서 샘플과 예측 항목을 선택하면 추론을 실행하고, 결과(CSV, 이미지)를 `ui/results/`에 저장합니다.

## 디렉토리 구조

```
ui/
├── main.py            # CLI 진입점
├── web.py             # 결과 이미지 확인용 Flask 뷰어
├── setup_links.sh     # ui/data 심볼릭 링크 생성 스크립트
├── backend/           # 예측 항목별 데이터 로딩, 추론, 시각화
├── utils/             # 터미널 메뉴, HW 사용량 출력, 타이머
├── html/              # web.py 템플릿
├── data               # (심볼릭 링크) 입력 샘플 디렉토리 — 저장소 미포함
└── results/           # 예측 결과 저장 위치 — 실행 시 자동 생성, 저장소 미포함
```

## 사전 준비

1. **모델 가중치**: `backend/`의 각 모듈은 import 시점에 아래 두 경로에서 `.pkl` 파일을 불러옵니다.
   - `samsung_release/injection_simulation/src/serialized_model/{모델명}.pkl` (모델)
   - `samsung_release/injection_simulation/params/{모델명}.pkl` (파라미터)
2. **샘플 데이터 연결**: 입력 샘플 디렉토리를 `ui/data`로 연결합니다.
   ```bash
   ./ui/setup_links.sh [샘플_데이터_경로]
   ```
3. **GPU**: `main.py`는 `CUDA_VISIBLE_DEVICES=0`으로 고정되어 있으며, HW 사용량 출력을 위해 NVIDIA GPU가 필요합니다.

## 샘플 데이터 구성

`ui/data` 아래의 각 하위 디렉토리가 하나의 샘플로 메뉴에 표시됩니다.

- 이름에 `MoldFlow`가 포함된 샘플은 검증용으로 간주되어 목록 하단에 정렬됩니다.
- 정확도 계산(`-ca`)을 사용하려면 샘플 디렉토리에 아래 정답 파일이 있어야 합니다.

| 예측 항목 | 정답 파일 |
|---|---|
| (Phone) Fill Time, (CoverRear) Fill Time | `filltime.csv` |
| (Phone) Deflection | `deflection.csv` |
| (CoverRear) Clamp Force | `clampforce.csv` |
| (CoverRear) Flow Front Temp. | `temperature_flowfront.csv` |

## 사용법

### CLI 실행

```bash
python ui/main.py        # 추론만 실행
python ui/main.py -ca    # 정답 파일이 있으면 정확도도 계산
```

1. 샘플을 선택합니다. (`Reload`: 샘플 목록 갱신, `Exit`: 종료)
2. 예측 항목을 선택합니다. (다중 선택 가능, `Back`: 샘플 선택으로 돌아가기)
3. 추론이 끝나면 결과가 `ui/results/{샘플명}/`에 저장됩니다.

### 결과 확인 (웹 뷰어)

```bash
python ui/web.py
```

`http://<호스트>:8050`에 접속하면 `ui/results/` 아래의 `.png`, `.gif` 파일을 샘플별로 확인할 수 있습니다.

## 예측 항목 및 출력 파일

| 메뉴 항목 | 모델명 | 출력 파일 |
|---|---|---|
| (Phone) Fill Time | `PhoneFillTime_25.12` | `filltime_predict.csv`, `phone_filltime.gif`, `phone_filltime.png` |
| (Phone) Deflection | `PhoneDeflection_25.12` | `deflection_predict.csv`, `phone_deflection_{norm,X,Y,Z}.png` |
| (CoverRear) Fill Time | `2601_filltime_cover_rear_distfeatures` (최초 배포: `03_filltime_cover_rear_distfeatures`) | `filltime_predict.csv`, `cover_rear_filltime.gif`, `cover_rear_filltime.png` |
| (CoverRear) Clamp Force | `CoverRearClampForce_25.12` | `clampforce_profile_predict.csv`, `clampforce.png` |
| (CoverRear) Flow Front Temp. | `flowfront_cover_rear` | `flowfront_temp_predict.csv`, `cover_rear_flowfront.png` |

새 예측 항목을 추가하려면 `backend/`에 예측 모듈과 `run_*` 함수를 추가하고, `utils/utils.py`의 `select_target()`와 `main.py`에 메뉴 항목을 연결합니다.
