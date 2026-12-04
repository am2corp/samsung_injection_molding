# 패치 안내: Phone 충전 시간 모델 학습 오류 수정 (fix_filltime_loss_scale)

`PhoneFilltimePredictor`의 학습 손실 함수(`mse()`)에서 출력 스케일이 잘못 적용되던 문제를 수정하여, **학습 과정이 정상화되었습니다.** 기존 코드로 새로 학습한 모델은 예측값이 실제보다 10배 작게 나왔습니다. 예측(`predict()`) 코드는 변경되지 않습니다.

- 대상 파일: `injection_simulation/src/model.py` (`PhoneFilltimePredictor.mse()`, 2줄)
- 정상 동작하던 기존 학습 모델은 재학습이 필요하지 않습니다.

## 적용 방법

프로젝트 Python 환경에서 실행해 주십시오. `<경로>`에는 프로젝트 폴더 또는 `model.py` 경로를 지정합니다.

```bash
python fix_filltime_loss_scale.py <경로> --dry-run     # 미리 보기 (파일 변경 없음)
python fix_filltime_loss_scale.py <경로>               # 패치 적용 + 자가 검증
python fix_filltime_loss_scale.py <경로> --check-only  # 검증만 실행
```

정상 적용 시 `Self-check PASSED`가 표시됩니다. 원본은 `model.py.bak_before_loss_scale_fix`로 백업되며, 이 파일을 `model.py`에 덮어쓰면 복구됩니다.
