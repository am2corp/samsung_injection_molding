# 패치 안내: 제품 노드–그리드 매핑 오류 수정 (fix_grid_mapping)

## 1. 개요

### 문제
`DataSetPhoneFillTimeFull.subsample_product_nodes()` 함수에서 제품(product) 노드를 그리드(grid)에 연결하는 과정에 오류가 있습니다.

서브샘플링된 노드 목록은 게이트(linker) 노드를 맨 앞에 두기 때문에 정렬되어 있지 않습니다. 그런데 기존 코드는 이 목록이 정렬되어 있다고 가정하고 연결을 계산하므로, 상당수의 제품 노드(게이트 노드 포함)가 **잘못된 그리드 셀에 연결**됩니다.

### 영향
- **제품 노드의 충전 시간(filltime) 예측이 메쉬의 노드 번호에 따라 달라집니다.** 형상이 완전히 같아도, 노드 번호만 바뀌면 (예: 러너 편집 후 재번호 부여) 예측 결과가 크게 달라질 수 있습니다.
- 러너 노드의 예측에는 영향이 없습니다.
- 학습 시에도 같은 함수가 사용되므로, **기존에 학습된 모델도 이 오류가 있는 데이터로 학습되었습니다.**

### 대상 파일
```
injection_simulation/src/pkg_module_tuple/DataSet/PhoneFillTime/DataSetPhoneFilltimeFull.py
```
함수: `subsample_product_nodes()` (4줄 수정)

### 제공 파일
| 파일 | 설명 |
|---|---|
| `fix_grid_mapping.py` | 자동 패치 + 자가 검증 스크립트 |
| `README_ko.md` | 본 안내서 |

---

## 2. 사전 준비

- 프로젝트를 실행하는 **Python 환경** (numpy, scipy 등이 설치된 환경)에서 실행해 주십시오.
  - 패치 적용 자체는 Python 표준 라이브러리만 사용합니다.
  - 적용 후 자가 검증 단계에서 프로젝트 모듈을 불러오므로 프로젝트 환경이 필요합니다.
- git은 필요하지 않습니다.
- 스크립트가 자동으로 백업을 만들지만, 가능하면 프로젝트 전체를 별도로 백업해 두시기를 권장합니다.

> 시스템에 따라 `python` 대신 `python3` 명령을 사용해 주십시오.

---

## 3. 적용 방법

`<경로>`에는 프로젝트 폴더(또는 `injection_simulation` 폴더), 혹은 대상 파일의 경로를 직접 지정할 수 있습니다. 폴더를 지정하면 스크립트가 대상 파일을 자동으로 찾습니다.

### 3-1. 미리 보기 (파일 변경 없음)
```bash
python fix_grid_mapping.py <경로> --dry-run
```
변경될 코드를 화면에 표시만 하고, 파일은 수정하지 않습니다.

### 3-2. 패치 적용
```bash
python fix_grid_mapping.py <경로>
```

정상 적용 시 출력 예:
```
Target:  .../DataSetPhoneFilltimeFull.py
Patched: .../DataSetPhoneFilltimeFull.py
Backup:  .../DataSetPhoneFilltimeFull.py.bak_before_grid_fix
Self-check PASSED: wrong grid links: 0
```

### 3-3. 검증만 실행
```bash
python fix_grid_mapping.py <경로> --check-only
```
파일을 수정하지 않고, 현재 코드가 올바르게 동작하는지만 확인합니다. (패치 전에는 `FAILED`, 패치 후에는 `PASSED`가 표시됩니다.)

---

## 4. 출력 메시지 안내

| 메시지 | 의미 | 조치 |
|---|---|---|
| `Patched` + `Self-check PASSED: wrong grid links: 0` | 정상 적용 및 검증 완료 | 5장(재학습)으로 진행 |
| `Already patched (the fix is present)` | 이미 수정이 반영된 파일 | 조치 불필요 (파일 변경 없음) |
| `ERROR: expected exactly 1 occurrence of the original code block ...` | 파일이 배포 당시 버전과 달라 자동 적용 불가 | **파일은 변경되지 않았습니다.** 4-1의 수동 적용 방법을 따라 주십시오 |
| `ERROR: backup already exists ...` | 이전 실행에서 만든 백업 파일이 존재 | 백업 파일을 다른 곳으로 옮긴 후 다시 실행 |
| `Self-check SKIPPED` | 프로젝트 모듈을 불러오지 못함 (환경 문제) | 프로젝트 Python 환경에서 `--check-only`로 다시 검증 |
| `Self-check FAILED` | 수정이 올바르게 반영되지 않음 | 4-1의 수동 적용 내용과 비교 후 문의 |

### 4-1. 수동 적용 방법 (자동 적용이 거부된 경우)

대상 파일의 `subsample_product_nodes()` 함수에서 `# Connect Product to the Grid` 주석 아래에 있는 다음 **4줄**을 찾아 주십시오. (줄 번호는 환경마다 다를 수 있으므로, 코드 내용으로 찾아 주십시오.)

**수정 전:**
```python
        _prod_senders_select = np.isin(self.product_id_senders,idx_sub)
        prod_id_senders_select_sub = self.product_id_senders[_prod_senders_select]
        sub_product_id_senders= np.searchsorted(prod_id_senders_select_sub,idx_sub)
        sub_grid_id_receivers = self.grid_id_receivers[_prod_senders_select]
```

**수정 후:** (위 4줄을 아래 내용으로 교체, 들여쓰기 유지)
```python
        _sorter = np.argsort(self.product_id_senders)
        _pos = _sorter[np.searchsorted(self.product_id_senders, idx_sub, sorter=_sorter)]
        assert np.array_equal(self.product_id_senders[_pos], idx_sub), "Each product node must have exactly one grid link"
        sub_product_id_senders = np.arange(len(idx_sub))
        sub_grid_id_receivers = self.grid_id_receivers[_pos]
```

수정 후 다음 명령으로 검증해 주십시오. `Self-check PASSED: wrong grid links: 0`이 표시되면 정상입니다.
```bash
python fix_grid_mapping.py <경로> --check-only
```

### 4-2. 되돌리기

백업 파일로 원본을 덮어쓰면 패치 전 상태로 복구됩니다.
```bash
cp DataSetPhoneFilltimeFull.py.bak_before_grid_fix DataSetPhoneFilltimeFull.py
```

---

## 5. 재학습 (필수)

기존 모델은 오류가 있는 매핑으로 학습되었기 때문에, **패치된 코드와 기존 체크포인트를 함께 사용하면 예측 정확도가 오히려 낮아질 수 있습니다.** 패치 적용 후 반드시 다음 모델을 재학습해 주십시오.

| 모델 | 학습 스크립트 |
|---|---|
| Phone 충전 시간 (filltime) | `main_filltime_phone.py` (`init_filltime_phone.py`) |
| Phone 변형 (deflection) | `main_deflection_phone.py` (`init_deflection_phone.py`) |

주의 사항:
- 패치된 코드에는 **재학습된 체크포인트만** 사용해 주십시오. 기존 체크포인트와 혼용하지 마십시오.
- 반대로, 기존 체크포인트를 계속 사용해야 하는 환경에서는 재학습이 완료될 때까지 패치 적용을 보류해 주십시오.

### 재학습 후 확인 권장 사항
- 검증용 샘플(Moldflow 해석 결과 보유)에서 기존 모델 대비 예측 정확도를 비교해 주십시오.
- **형상은 같고 노드 번호만 다른 두 모델**(예: 러너만 재편집한 모델)을 예측했을 때, 제품 노드의 충전 시간 결과가 거의 동일하게 나오는지 확인해 주십시오. 패치 전에는 이 경우 결과가 크게 달라질 수 있었습니다.
- 예측 비교 시에는 서브샘플링이 무작위이므로 `np.random.seed(0)` 등으로 시드를 고정해 주십시오.

---

## 6. 문의

적용 중 오류 메시지가 발생하거나 검증이 통과하지 않는 경우, 스크립트의 **전체 출력 내용**을 함께 전달해 주시면 신속히 확인하겠습니다.
