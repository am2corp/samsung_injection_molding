# `injection_simulation` 패키지

사출 성형 시뮬레이션 AI의 핵심 패키지입니다. 시뮬레이션 원본 데이터(`.sdy` 폴더의 CSV)를 읽어 전처리하는 단계부터, 학습된 모델을 불러와 예측하는 **모델 인터페이스**까지 포함합니다.

핵심 딥러닝 모델(JAX/Flax)은 이 패키지에 소스 코드 형태로 들어있지 않고, `model_export/`에서 **export된 함수(serialized model)와 파라미터** 형태로 제공됩니다. 이 패키지는 이를 불러와 입력 데이터를 준비하고 호출하는 역할을 합니다.

## 디렉토리 구조

```
injection_simulation/
├── __init__.py              # 패키지 진입점: 모델 이름 매핑(MODEL_NAME_DICT), 데이터 클래스, get_args()
├── params/                  # 학습된 모델 파라미터 (*.pkl)
└── src/
    ├── model.py             # 모델 인터페이스 (Predictor 클래스들)
    ├── serialized_model/    # export된 모델 함수 (*.pkl), 트리거 XGBoost 모델 (*.json)
    ├── pkg_module_tuple/    # 2025년 주요 개발 소스 코드 (데이터 처리)
    ├── data/                # 이전 버전 데이터 처리 모듈 (temperature / filltime 모델에서 사용)
    ├── train_utils/, optimize/, curriculum/, args/   # 학습 관련 유틸리티
    ├── viz_utils/           # 시각화 (그림, GIF)
    └── ij_types.py          # 공용 타입 정의
```

## `src/pkg_module_tuple/` — 2025년 주요 개발 코드

2025년에 개발된 모델(Phone FillTime, Phone Deflection, Cover Rear ClampForce 등)의 데이터 처리 코드가 모여 있습니다. 모델별 하위 폴더(`CoverRearClampForce`, `CoverRearFillTime`, `PhoneDeflection`, `PhoneFillTime`)로 나뉘며, 데이터는 다음 순서로 처리됩니다.

| 단계 | 폴더 | 역할 |
|---|---|---|
| 1 | `RawData/` | `.sdy` 폴더의 CSV 파일(좌표, 게이트, 밸브 게이트 컨트롤러, 물성 등)을 읽어 구조화 |
| 2 | `Features/` | 원본 데이터로부터 모델 입력 특징량 계산 |
| 3 | `DataSet/` | 모델에 바로 입력할 수 있는 형태의 데이터셋 구성 (학습/추론용) |

공통 유틸리티(캐시, 1D 요소 추출, senders/receivers 그래프 구성, 시각화 등)는 `utils/`에 있습니다.

## `src/model.py` — 모델 인터페이스

export된 모델을 불러와 예측을 수행하는 인터페이스입니다.

- `Model`: `serialized_model/`의 export된 함수와 `params/`의 파라미터를 불러옵니다.
- 모델별 Predictor 클래스: 입력 데이터를 받아 예측, 결과의 DataFrame 변환, 그림/GIF 생성 등을 제공합니다.

| 클래스 | 대상 |
|---|---|
| `Predictor` | 온도 (temperature) |
| `FilltimePredictor` | Cover Rear / Stand 충전 시간 |
| `PhoneFilltimePredictor` | Phone 충전 시간 |
| `FlowfrontPredictor` | Cover Rear 유동 선단 |
| `ClampforcePredictor` | Cover Rear 형체력 (밸브 게이트 트리거 시간은 XGBoost로 예측) |
| `PhoneDeflectionPredictor` | Phone 변형 |

사용할 모델 파일 이름은 `__init__.py`의 `MODEL_NAME_DICT`에서 지정합니다.

## 모델 업데이트 흐름

1. `model_export/`의 export 스크립트로 모델 함수(`*.pkl`)와 파라미터(`*.pkl`)를 생성합니다.
2. 모델 함수는 `src/serialized_model/`에, 파라미터는 `params/`에 둡니다.
3. `__init__.py`의 `MODEL_NAME_DICT`에서 해당 모델 이름을 갱신합니다.
