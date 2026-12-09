# Samsung 사출 성형 시뮬레이션 AI

사출 성형 해석 결과(충전 시간, 온도, 유동 선단, 변형량, 형체력 등)를 딥러닝 모델(JAX)로 예측하는 프로젝트입니다.
각 디렉토리의 상세 내용은 해당 디렉토리의 `README.md`를 참고하세요. 각 모델의 입력 데이터 및 형상 가정은 [`MODEL_ASSUMPTIONS.md`](MODEL_ASSUMPTIONS.md)에 정리되어 있습니다.

## 사용 흐름

1. **모델 개발**: 모델 학습 및 실험은 별도로 진행한 뒤, `model_export/`의 export 스크립트로 배포용 모델을 생성합니다.
2. **모델 저장**: export된 모델(`jax.export` 함수)과 파라미터는 `samsung_release/injection_simulation/` 패키지 안에 저장됩니다.
3. **고객사 배포**: `samsung_release/` 디렉토리의 내용이 고객사에 전달되는 배포물입니다. 배포 이후의 수정 사항은 `patches/`의 패치로 전달합니다.
4. **결과 확인**: `ui/`는 예측 결과를 빠르게 확인하기 위한 내부용 CLI 도구입니다. 고객사는 자체 UI를 사용하고 있습니다.

## 디렉토리 구조

```
.
├── model_export/              # AI 개발용: 모델 구조, 학습, export
├── samsung_release/           # 고객사 배포용 메인 패키지
├── patches/                   # 배포 이후 고객사에 전달한 패치
└── ui/                        # CLI 기반 테스트 인터페이스
```

### `model_export/`
AI 개발 측 디렉토리입니다. 핵심 DL 아키텍처, 학습 과정, 모델 export 스크립트를 포함합니다.

- `model_pkg/`: 모델 아키텍처(`filltime_model`, `temperature_model`, `tot_model`, `PhoneFillTime` 등), `trainer.py`, `exporter.py`
- `train_*.py`, `eval_*.py`: 학습 및 평가 스크립트
- `export_*.py`: 학습된 모델을 배포용(`jax.export`)으로 변환하는 스크립트
- `injection_simulation`: `samsung_release/injection_simulation`을 가리키는 심볼릭 링크

### `samsung_release/`
고객사에 배포되는 메인 디렉토리입니다.

- `injection_simulation/`: 데이터 전처리, 피처 추출, 직렬화된 모델 로딩 및 추론을 담당하는 핵심 라이브러리 (`import injection_simulation as ij`)
- `init_*.py`: 대상(제품 × 예측 항목)별 모델 초기화 예제
- `main_*.py`: 대상별 추론 실행 예제 (예: `main_filltime_phone.py`)
- `Tutorial.ipynb`: 사용법 튜토리얼
- `test_scripts/`: 내부 테스트용 스크립트 (배포 시 제외)
- `data`: 테스트 데이터 디렉토리를 가리키는 심볼릭 링크 (배포 시 제외)

### `patches/`
배포 이후 고객사에 전달한 패치입니다. 날짜별 디렉토리(`YYYY_MM_DD/`)에 자동 패치 + 자가 검증 스크립트(`fix_*.py`)와 안내서(`README_ko.md`)가 들어 있습니다. 이 저장소의 `samsung_release/`에는 이미 적용되어 있습니다. 패치 이력과 새 패치 작성 방법은 [`patches/README.md`](patches/README.md)를 참고하세요.

### `ui/`
`samsung_release`의 모델을 빠르게 테스트하기 위한 CLI 기반 인터페이스입니다. 내부 확인용이며, 고객사는 자체 UI를 사용합니다.

- `main.py`: CLI 진입점. `ui/data/`의 샘플을 선택해 예측 실행 (`-ca` 옵션으로 정확도 계산)
- `backend/`: 대상별 예측 함수
- `web.py`: 예측 결과 이미지(`results/`)를 브라우저에서 확인하기 위한 간단한 Flask 뷰어

## 지원 모델

예측 항목 × 제품별 모델 이름입니다. (`samsung_release/injection_simulation/__init__.py`의 `MODEL_NAME_DICT`)

| 예측 항목 | cover_rear | phone |
|---|---|---|
| filltime | `2601_filltime_cover_rear_distfeatures`* | `PhoneFillTime_25.12` |
| flowfront | `flowfront_cover_rear` | |
| deflection | | `PhoneDeflection_25.12` |
| clampforce | `CoverRearClampForce_25.12` | |

\* 2024년 최초 배포 이후 업데이트된 모델입니다(2025년 업데이트). 최초 배포 모델은 `03_filltime_cover_rear_distfeatures`이며, `MODEL_NAME_DICT`에는 아직 최초 배포 모델로 지정되어 있습니다.

## 실행 환경

패키지 목록은 두 가지 파일로 제공됩니다.

| 파일 | 설명 |
|---|---|
| `requirements-min.txt` | 실행에 필요한 최소 패키지만 버전을 고정한 목록입니다. 이 목록으로 설치하여 동작을 테스트하였으며, **새 환경 구성 시 권장**합니다. |
| `requirements.txt` | 개발 및 배포 시 사용한 Docker 컨테이너 환경의 전체 패키지 목록입니다(`pip freeze`). 배포 환경을 그대로 재현해야 할 때 참고용으로 사용합니다. |

- Python 3.11
- 주요 패키지: `jax`/`jaxlib` 0.4.30 (CUDA 12), `flax` 0.8.5, `optax` 0.2.2, `xgboost` 3.1.2, `pandas` 2.3.3, `Flask` 3.1.2

```bash
# 권장: 테스트된 최소 패키지 구성
pip install -r requirements-min.txt

# 배포 당시 환경 전체 재현
pip install -r requirements.txt
```

## 초기 설정

저장소를 받은 후, 아래 스크립트로 필요한 심볼릭 링크를 생성합니다.

```bash
./setup_links.sh [데이터_경로]
```

- `model_export/injection_simulation` → `samsung_release/injection_simulation`
- `samsung_release/test_scripts/model_pkg` → `model_export/model_pkg`
- `samsung_release/data` → 입력한 데이터 경로 (인자로 주지 않으면 실행 중 입력 요청)
  - 개발 당시 데이터 경로: `/home/data/samsung/data_for_learning`

## 저장소에 포함되지 않는 항목

아래 항목은 용량 및 보안 문제로 저장소에 포함되지 않으므로 별도로 준비해야 합니다.

- **AI 모델 가중치 (`*.pkl`)**: 모델명이 같은 두 파일이 한 쌍으로 함께 사용되며, 둘 다 있어야 추론이 가능합니다.
  - `samsung_release/injection_simulation/src/serialized_model/{모델명}.pkl`: 직렬화된 모델
  - `samsung_release/injection_simulation/params/{모델명}.pkl`: 모델 파라미터
- **데이터 디렉토리 (`samsung_release/data`)**: 테스트 목적으로만 사용되며, `setup_links.sh`로 심볼릭 링크를 연결합니다.
- **Docker 이미지 (`ijsim_v1_2025.tar`)**: 배포에 사용된 컨테이너 이미지입니다. `docker load -i ijsim_v1_2025.tar`로 불러올 수 있습니다.
  
