# 패치 안내: Phone 충전 시간 모델 학습 오류 수정 (fix_filltime_loss_scale)

`PhoneFilltimePredictor`의 학습 손실 함수(`mse()`)에서 출력 스케일이 잘못 적용되던 문제를 수정하여, **학습 과정이 정상화되었습니다.** 기존 코드로 새로 학습한 모델은 예측값이 실제보다 10배 작게 나왔습니다. 또한 스케일러 사용 여부를 선택할 수 있는 `use_scaler` 옵션이 추가되었습니다.

- 대상 파일: `injection_simulation/src/model.py` (`PhoneFilltimePredictor` 클래스)
- 정상 동작하던 기존 학습 모델은 재학습 없이 기본 설정 그대로 사용하시면 됩니다.

## 적용 방법

프로젝트 Python 환경에서 실행해 주십시오. `<경로>`에는 프로젝트 폴더 또는 `model.py` 경로를 지정합니다.

```bash
python fix_filltime_loss_scale.py <경로> --dry-run     # 미리 보기 (파일 변경 없음)
python fix_filltime_loss_scale.py <경로>               # 패치 적용 + 자가 검증
python fix_filltime_loss_scale.py <경로> --check-only  # 검증만 실행
```

정상 적용 시 `Self-check PASSED`가 표시됩니다. 원본은 `model.py.bak_before_loss_scale_fix`로 백업되며, 이 파일을 `model.py`에 덮어쓰면 복구됩니다. 이 패치의 이전 버전을 이미 적용하신 경우에도 같은 명령으로 업데이트됩니다.

## 스케일러 사용 여부 선택

```python
model = ij.Model.phone.filltime.from_name(MODEL_NAME)                    # 스케일러 사용 (기본값)
model = ij.Model.phone.filltime.from_name(MODEL_NAME, use_scaler=False)  # 스케일러 미사용
```

> **주의:** 예측할 때는 반드시 **학습할 때와 같은 `use_scaler` 값**을 사용해 주십시오. 값이 다르면 예측값이 10배 차이 납니다. 이 설정은 파라미터 파일에 저장되지 않습니다.

패치 전 코드로 새로 학습하여 예측값이 10배 작게 나오는 모델은, 재학습 없이 `use_scaler=False`로 사용하실 수 있습니다.
