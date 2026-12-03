# 패치 안내: 변형(deflection) 모델의 180도 회전 시 예측 결과 불일치 수정 및 예측 방향 복원 (fix_y_direction_deflection)

## 1. 개요

### 문제
PhoneDeflection 모델은 **스마트폰과 같은 막대(bar) 형태의 제품**을 대상으로 개발되었으며, **학습과 예측에 사용되는 모든 샘플에서 X, Y 좌표계가 동일하게 고정되어 있다고 가정**합니다. 즉, 제품의 길이 방향은 Y축, 폭 방향은 X축, 두께 방향은 Z축과 항상 같은 방식으로 일치해야 합니다. 다른 유형의 형상에서는 이러한 가정이 성립하지 않을 수 있습니다.

좌표계가 중요한 이유는 다음과 같습니다.
- **공간 그리드:** 모델은 X, Y, Z축에 정렬된 박스로 제품을 감싸고, 이를 셀로 나누어 제품 전체의 형상을 학습합니다. 이 그리드는 길이 = Y축, 폭 = X축, 두께 = Z축을 전제로 설계되어 있으며, 제품과 함께 회전하지 않습니다.
- **절대 좌표 입력:** 모델은 각 노드의 X, Y, Z 위치를 입력으로 직접 사용하므로, 학습된 위치–변형의 관계는 학습 시의 배치 방향에 묶여 있습니다.
- **변형은 방향을 가진 값(벡터)입니다:** 각 노드의 변형 (X, Y, Z 성분)은 좌표계의 방향에 따라 성분 값이 달라집니다.

전처리(`RawDataForPhoneDeflection`)는 이미 제품의 길이 방향이 Y축이 되도록 X/Y를 교환하고 (`_check_xy`, 학습 데이터의 변형 성분도 같은 방식으로 교환), 러너 시작 노드를 X = 0, Y = 0으로 이동합니다 (`_center_to_start_node`). 이 처리로 0도와 90도, 180도와 270도 회전은 각각 같은 입력이 됩니다. 그러나 다음 두 가지 문제가 남아 있습니다.

1. **180도 회전된 제품은 길이 방향은 같아도 Y축 방향이 반대**이므로, 그리드 상에서 제품의 앞뒤가 뒤바뀐 다른 입력으로 모델에 전달됩니다.
2. **예측 결과 (`predict_to_df`)의 X, Y 성분이 전처리된 좌표계 기준으로 출력됩니다.** X/Y가 교환된 제품의 경우, 출력된 `X` 열은 실제로는 원래 메쉬의 Y 방향 변형이고, `Y` 열은 원래 X 방향 변형의 부호를 바꾼 값입니다.

본 패치는 다음과 같이 수정합니다.
- `_center_to_start_node` 바로 뒤에 `_fix_y_direction` 단계를 추가하여, **제품이 항상 러너 시작 노드의 +Y 쪽에 위치**하도록 합니다. 제품이 -Y 쪽에 있으면 Z축 기준으로 180도 회전합니다: (x, y) → (-x, -y). 이는 회전이며 대칭(미러)이 아니므로, 제품 형상과 러너 시작 노드 위치는 그대로 유지됩니다. 학습 데이터의 변형 X, Y 성분도 같은 방식으로 회전합니다.
- 전처리에서 적용된 X/Y 회전(교환 및 180도 회전)을 2×2 행렬 `xy_transform`으로 저장하고, **`predict_to_df`가 예측된 X, Y 성분을 원래 메쉬의 좌표계로 되돌려 출력**합니다.
- 부수 수정: `RawDataForPhoneDeflection_df.from_files`가 존재하지 않는 인자(`filltime=`)를 `_processing`에 전달하여 호출 시 오류가 발생하던 문제를 수정합니다 (`deflection=`으로 전달).

### 영향
- **같은 제품을 180도 회전하면 변형 예측 결과가 달라집니다.** 패치 후에는 0 / 90 / 180 / 270도 회전된 같은 제품이 모두 동일한 입력으로 처리됩니다.
- **패치 전 `predict_to_df`의 X, Y 성분은 X/Y가 교환된 제품에 대해 원래 좌표계와 다른 방향으로 출력되었습니다.** 패치 후에는 항상 입력 메쉬의 좌표계 기준으로 출력됩니다. Z 성분과 변형의 크기 (√(X²+Y²+Z²))는 패치 전후 모두 영향이 없습니다.
- 학습 시에도 같은 전처리가 사용되므로, **기존에 학습된 모델은 +Y 쪽과 -Y 쪽 제품이 섞인 데이터로 학습되었습니다.**
- 제품이 러너 시작 노드의 양쪽에 걸쳐 있어 방향을 판단할 수 없는 경우 (|평균 Y| ≤ Y 방향 길이의 10%), 좌표는 변경되지 않고 경고가 표시됩니다. (4-3 참조)
- **임의 각도 회전** (예: 30도, 70도) 및 **좌우 대칭(미러) 형상**은 본 패치의 대상이 아닙니다. 임의 각도로 회전된 제품은 그리드가 제품에 맞지 않게 되어 (빈 셀 증가, 해상도 저하) 결과가 달라지며, 이에 대한 자동 정렬은 본 모델의 기존 범위를 벗어나는 기능이므로 필요 시 별도 지원으로 협의해 주십시오.

### 대상 파일
```
injection_simulation/src/pkg_module_tuple/RawData/PhoneDeflection/RawDataForPhoneDeflection.py
injection_simulation/src/pkg_module_tuple/RawData/PhoneDeflection/RawDataForPhoneDeflection_df.py
injection_simulation/src/pkg_module_tuple/DataSet/PhoneDeflection/DataSetPhoneDeflection.py
injection_simulation/src/model.py
```
| 파일 | 수정 내용 |
|---|---|
| `RawDataForPhoneDeflection.py` | `from_files()` 수정, `_fix_y_direction()` · `_get_xy_transform()` 신규 메서드, `xy_transform` 필드 추가 |
| `RawDataForPhoneDeflection_df.py` | `_processing()` 수정, `_fix_y_direction()` · `_get_xy_transform()` 신규 메서드, `xy_transform` 필드 추가, `from_files()` 부수 수정 |
| `DataSetPhoneDeflection.py` | `xy_transform` 필드 추가, `from_rawdata()` 수정 |
| `model.py` | `PhoneDeflectionPredictor.predict_to_df()` 수정 |

### 제공 파일
| 파일 | 설명 |
|---|---|
| `fix_y_direction_deflection.py` | 자동 패치 + 자가 검증 스크립트 |
| `README_ko.md` | 본 안내서 |

---

## 2. 사전 준비

- 프로젝트를 실행하는 **Python 환경** (numpy, pandas, jax 등이 설치된 환경)에서 실행해 주십시오.
  - 패치 적용 자체는 Python 표준 라이브러리만 사용합니다.
  - 적용 후 자가 검증 단계에서 프로젝트 모듈을 불러오므로 프로젝트 환경이 필요합니다.
- git은 필요하지 않습니다.
- 스크립트가 자동으로 백업을 만들지만, 가능하면 프로젝트 전체를 별도로 백업해 두시기를 권장합니다.
- 본 패치는 2026_11_19 패치(`fix_grid_mapping`) 및 2026_11_26 패치(`fix_y_direction`, 충전 시간 모델)와 다른 파일을 수정하므로, 적용 순서는 상관없습니다.

> 시스템에 따라 `python` 대신 `python3` 명령을 사용해 주십시오.

---

## 3. 적용 방법

`<경로>`에는 프로젝트 폴더 또는 `injection_simulation` 폴더를 지정해 주십시오. 스크립트가 4개의 대상 파일을 자동으로 찾습니다.

본 패치는 **4개 파일을 한 번에 수정**합니다. 한 파일이라도 자동 적용이 불가능하면, **어떤 파일도 변경하지 않습니다.**

### 3-1. 미리 보기 (파일 변경 없음)
```bash
python fix_y_direction_deflection.py <경로> --dry-run
```
변경될 코드를 파일별로 화면에 표시만 하고, 파일은 수정하지 않습니다.

### 3-2. 패치 적용
```bash
python fix_y_direction_deflection.py <경로>
```

정상 적용 시 출력 예:
```
Target:  .../injection_simulation
Patched: .../RawDataForPhoneDeflection.py
Backup:  .../RawDataForPhoneDeflection.py.bak_before_y_direction_deflection
Patched: .../RawDataForPhoneDeflection_df.py
Backup:  .../RawDataForPhoneDeflection_df.py.bak_before_y_direction_deflection
Patched: .../DataSetPhoneDeflection.py
Backup:  .../DataSetPhoneDeflection.py.bak_before_y_direction_deflection
Patched: .../model.py
Backup:  .../model.py.bak_before_y_direction_deflection
Self-check PASSED: 0/90/180/270 degree rotations give identical inputs, deflection returned in original axes
```

### 3-3. 검증만 실행
```bash
python fix_y_direction_deflection.py <경로> --check-only
```
파일을 수정하지 않고, 현재 코드가 올바르게 동작하는지만 확인합니다. (패치 전에는 `FAILED`, 패치 후에는 `PASSED`가 표시됩니다.)

---

## 4. 출력 메시지 안내

| 메시지 | 의미 | 조치 |
|---|---|---|
| `Patched` (4개 파일) + `Self-check PASSED: ...` | 정상 적용 및 검증 완료 | 5장(재학습)으로 진행 |
| `Already patched (the fix is present in all 4 files)` | 이미 수정이 반영된 상태 | 조치 불필요 (파일 변경 없음) |
| `ERROR: <파일명>: expected exactly 1 anchor for '...'` 또는 `ERROR: ... the call to _center_to_start_node was not found ...` | 파일이 배포 당시 버전과 달라 자동 적용 불가 | **어떤 파일도 변경되지 않았습니다.** 4-1의 수동 적용 방법을 따라 주십시오 |
| `ERROR: the fix is only partly present ...` | 수정의 일부만 반영된 상태 | **어떤 파일도 변경되지 않았습니다.** 4-1과 비교하여 누락된 부분을 추가해 주십시오 |
| `ERROR: backup already exists ...` | 이전 실행에서 만든 백업 파일이 존재 | 표시된 백업 파일을 다른 곳으로 옮긴 후 다시 실행 |
| `Self-check SKIPPED` | 프로젝트 모듈을 불러오지 못함 (환경 문제) | 프로젝트 Python 환경에서 `--check-only`로 다시 검증 |
| `Self-check FAILED` (원인 메시지 함께 표시) | 수정이 올바르게 반영되지 않음 | 4-1의 수동 적용 내용과 비교 후 문의 |
| `UserWarning: Product lies on both sides of the start node along Y ...` (학습/예측 중) | 제품이 러너 시작 노드의 양쪽에 걸쳐 있어 방향을 판단할 수 없음. 좌표는 변경되지 않음 | 오류가 아님. 4-3 참조 |

### 4-1. 수동 적용 방법 (자동 적용이 거부된 경우)

다음 4개 파일을 수정해 주십시오. (줄 번호는 환경마다 다를 수 있으므로, 코드 내용으로 찾아 주십시오.)

#### (1) `RawDataForPhoneDeflection.py` 및 `RawDataForPhoneDeflection_df.py` (두 파일 모두 동일하게 수정)

두 파일의 차이는 다음과 같습니다.
- 수정 위치: `RawDataForPhoneDeflection.py`는 `from_files()` 함수, `RawDataForPhoneDeflection_df.py`는 `_processing()` 함수
- 변수 이름: `RawDataForPhoneDeflection.py`는 `element_1d_process`, `RawDataForPhoneDeflection_df.py`는 `element_1d_processor`

**① 필드 추가:** 클래스 상단의 `deflection:pd.DataFrame = None` 바로 다음에 추가합니다.
```python
    deflection:pd.DataFrame = None

    # 2x2 matrix T applied to (X, Y) by the preprocessing: [x, y]_processed = T @ [x, y]_original
    xy_transform: np.ndarray = None
```

**② 호출 추가:** `cls._center_to_start_node(...)` 호출 다음, `merge_with_coordinates(...)` 바로 앞에 1줄을 추가합니다.

**수정 전:**
```python
        coordinates = cls._center_to_start_node(...)
        element_1d_process.merge_with_coordinates(coord_df=coordinates)
```

**수정 후:**
```python
        coordinates = cls._center_to_start_node(...)
        coordinates, has_flipped = cls._fix_y_direction(coordinates_df=coordinates, edges_df=edges)
        element_1d_process.merge_with_coordinates(coord_df=coordinates)
```

**③ 변형 성분 회전:** `if has_permuted:` 블록 (`deflection = deflection_flip`으로 끝나는 부분) 바로 다음에, `if has_permuted:`와 같은 들여쓰기로 추가합니다.
```python
            if has_permuted:
                ...
                deflection = deflection_flip

            if has_flipped:
                deflection = deflection.copy()
                deflection[['X','Y']] = -deflection[['X','Y']]
```

**④ 반환값에 추가:** 함수 끝의 `return cls(...)`에서 `deflection=deflection` 다음에 1줄을 추가합니다. (`deflection=deflection` 뒤에 쉼표가 없으면 쉼표를 추가해 주십시오.)
```python
            deflection=deflection,
            xy_transform=cls._get_xy_transform(has_permuted=has_permuted, has_flipped=has_flipped),
        )
```

**⑤ 새 메서드 추가:** `def _center_to_start_node(` 위의 `@classmethod` 바로 앞에 다음 두 메서드를 추가합니다. (클래스 내부 들여쓰기 유지)
```python
    @classmethod
    def _fix_y_direction(
        cls,
        coordinates_df: pd.DataFrame,
        edges_df: pd.DataFrame,
        ambiguity_ratio: float = 0.1,
    ) -> tp.Tuple[pd.DataFrame, bool]:
        """
        Resolve the 180-degree ambiguity left by _check_xy (which only puts the length along Y).
        Must run after _center_to_start_node (start node at X=0, Y=0).

        Convention: the product lies on the +Y side of the start node.
        If the product centroid is clearly on the -Y side, rotate 180 degrees around Z: (x, y) -> (-x, -y).
        If |mean Y| <= ambiguity_ratio * (Y extent), the direction cannot be decided reliably:
        coordinates are kept unchanged and a warning is raised.

        Returns the coordinates and a flip indicator, used to rotate the deflection the same way.
        """
        import warnings

        product_idx = np.unique(edges_df.values)
        product_y = coordinates_df.loc[coordinates_df.index.intersection(product_idx), "Y"].values

        mean_y = product_y.mean()
        extent_y = product_y.max() - product_y.min()

        if abs(mean_y) <= ambiguity_ratio * extent_y:
            warnings.warn(
                "Product lies on both sides of the start node along Y "
                f"(mean Y={mean_y:.4g}, Y extent={extent_y:.4g}): Y direction kept unchanged. "
                "Predictions for this part may depend on its orientation."
            )
            return coordinates_df, False

        has_flipped = False
        if mean_y < 0:
            has_flipped = True
            coordinates_df = coordinates_df.copy()
            coordinates_df[["X", "Y"]] = -coordinates_df[["X", "Y"]]

        return coordinates_df, has_flipped

    @classmethod
    def _get_xy_transform(cls, has_permuted: bool, has_flipped: bool) -> np.ndarray:
        """
        2x2 matrix T of the (X, Y) changes made by _check_xy and _fix_y_direction:
            [x, y]_processed = T @ [x, y]_original
        T is a rotation (orthogonal), so the inverse is T.T: used to bring predicted deflections
        back to the original axes.
        """
        T = np.eye(2)
        if has_permuted:
            T = np.array([[0., 1.], [-1., 0.]]) @ T   # (x, y) -> (y, -x)
        if has_flipped:
            T = -np.eye(2) @ T                        # (x, y) -> (-x, -y)
        return T

```

**⑥ 부수 수정 (`RawDataForPhoneDeflection_df.py`만 해당):** `from_files()` 함수에서 `cls._processing(...)` 호출의 인자를 수정합니다.

**수정 전:**
```python
            filltime=deflection,
```

**수정 후:**
```python
            deflection=deflection,
```

#### (2) `DataSetPhoneDeflection.py`

**① 필드 추가:** 클래스 필드의 `runner_coordinates: ... = None` 바로 다음에 추가합니다.
```python
    runner_coordinates: Array[float, Shape["n_runner, xyz"]] = None

    # (X, Y) rotation applied by the preprocessing: [x, y]_processed = xy_transform @ [x, y]_original
    # Used to bring predicted deflections back to the original axes (see PhoneDeflectionPredictor.predict_to_df)
    xy_transform: Array[float, Shape["2, 2"]] = None
```

**② `from_rawdata()` 함수:** `return cls(...)`의 `node_deflection=deflection,` 다음에 1줄을 추가합니다.
```python
            node_deflection=deflection,

            xy_transform=getattr(raw_data, 'xy_transform', None),
        )
```

#### (3) `model.py`

`PhoneDeflectionPredictor` 클래스의 `predict_to_df()` 함수를 수정합니다. (`model.py`에는 같은 이름의 함수가 여러 개 있으므로, `PhoneDeflectionPredictor` 클래스 안의 함수인지 확인해 주십시오.)

**수정 전:**
```python
        pred = self.predict(params=params,batch=batch)
        index = batch.node_raw_idx

        pred_df = pd.DataFrame(data=pred,
```

**수정 후:**
```python
        pred = np.array(self.predict(params=params,batch=batch))
        index = batch.node_raw_idx

        # Bring X, Y back to the original axes (T is a rotation, so T^-1 = T^T; in row form: v @ T).
        xy_transform = getattr(batch, 'xy_transform', None)
        if xy_transform is not None:
            pred[:, :2] = pred[:, :2] @ np.asarray(xy_transform)

        pred_df = pd.DataFrame(data=pred,
```

수정 후 다음 명령으로 검증해 주십시오. `Self-check PASSED: ...`가 표시되면 정상입니다.
```bash
python fix_y_direction_deflection.py <경로> --check-only
```

### 4-2. 되돌리기

각 파일의 백업 파일로 원본을 덮어쓰면 패치 전 상태로 복구됩니다. (4개 파일 모두 되돌려 주십시오.)
```bash
cp RawDataForPhoneDeflection.py.bak_before_y_direction_deflection RawDataForPhoneDeflection.py
cp RawDataForPhoneDeflection_df.py.bak_before_y_direction_deflection RawDataForPhoneDeflection_df.py
cp DataSetPhoneDeflection.py.bak_before_y_direction_deflection DataSetPhoneDeflection.py
cp model.py.bak_before_y_direction_deflection model.py
```

### 4-3. 방향 판단 경고 (UserWarning) 안내

패치 후 학습 또는 예측용 데이터를 불러올 때 (`for_train`, `for_inference` 등), 다음과 같은 경고가 표시될 수 있습니다.
```
UserWarning: Product lies on both sides of the start node along Y (mean Y=0.0012, Y extent=0.0650): Y direction kept unchanged. Predictions for this part may depend on its orientation.
```

**발생 조건**
- `_fix_y_direction`은 러너 시작 노드(X = 0, Y = 0) 기준으로 **제품 노드의 평균 Y 좌표(`mean Y`)의 부호**를 보고 제품의 방향을 판단합니다.
- 다음 조건에서는 방향을 신뢰성 있게 판단할 수 없으므로 경고를 표시합니다.
  ```
  |mean Y| ≤ 0.1 × (Y extent)      ※ Y extent = 제품의 Y 방향 길이 (최대 Y − 최소 Y)
  ```
- 대표적인 경우는 **게이트(러너 시작 노드)가 제품의 중앙 부근에 있어 제품이 +Y 쪽과 -Y 쪽에 거의 균등하게 걸쳐 있는 경우**입니다. 일반적인 Phone 부품처럼 제품이 시작 노드의 한쪽에 위치하는 경우에는 발생하지 않습니다.
- 메시지의 `mean Y`, `Y extent` 값은 입력 데이터의 좌표 단위 (예: m) 그대로 표시됩니다.

**경고 시 동작**
- 좌표와 변형 성분은 **180도 회전되지 않고** 기존과 동일하게 처리됩니다. 즉, 해당 제품의 입력에 대해서는 패치 전과 같은 상태입니다. (`predict_to_df`의 원래 좌표계 복원은 이 경우에도 정상적으로 적용됩니다.)
- 이런 제품에서 부호만으로 판단하면, 메쉬의 작은 차이 (재메쉬, 러너 편집 등)만으로 판단 결과가 바뀌어 거의 같은 제품이 180도 다르게 처리될 수 있습니다. 이를 피하기 위해 판단을 하지 않고 경고만 표시합니다.
- 오류가 아니며, 학습 및 예측은 정상적으로 계속 진행됩니다.

**조치**
- 해당 제품은 **180도 회전 방향에 따라 예측 결과가 달라질 수 있습니다.** 학습 데이터와 같은 방향으로 배치하여 사용해 주십시오.
- 학습 데이터에서 이 경고가 자주 발생하는 경우, 경고가 표시된 샘플 이름과 메시지 전체를 전달해 주시면 별도로 검토하겠습니다.

---

## 5. 재학습 (필수)

기존 모델은 +Y 쪽과 -Y 쪽 제품이 섞인 데이터로 학습되었기 때문에, **패치된 코드와 기존 체크포인트를 함께 사용하면 예측 정확도가 오히려 낮아질 수 있습니다.** 패치 적용 후 반드시 다음 모델을 재학습해 주십시오.

| 모델 | 학습 스크립트 |
|---|---|
| Phone 변형 (deflection) | `main_deflection_phone.py` (`init_deflection_phone.py`) |

주의 사항:
- 패치된 코드에는 **재학습된 체크포인트만** 사용해 주십시오. 기존 체크포인트와 혼용하지 마십시오.
- 반대로, 기존 체크포인트를 계속 사용해야 하는 환경에서는 재학습이 완료될 때까지 패치 적용을 보류해 주십시오.
- 2026_11_19 패치(`fix_grid_mapping`)도 변형 모델의 재학습이 필요합니다. 아직 적용하지 않으셨다면, **두 패치를 모두 적용한 후 한 번에 재학습**해 주십시오.
- 본 패치는 Phone 변형(deflection) 모델에만 적용됩니다. Phone 충전 시간(filltime) 모델은 2026_11_26 패치(`fix_y_direction`)를 적용해 주십시오.
- **`predict_to_df`의 출력은 패치 후 입력 메쉬의 좌표계 기준입니다.** 기존에 X/Y가 교환된 제품의 결과를 사용자 측에서 별도로 변환하여 사용하고 계셨다면, 패치 후에는 그 변환을 제거해 주십시오. (중복 변환 시 방향이 잘못됩니다.)
- `predict()`와 `predict_to_figs()`의 결과는 기존과 같이 **전처리된 좌표계 기준**입니다. (`predict_to_figs()`는 전처리된 좌표 위에 그려지므로 그림은 일관됩니다.) 입력 메쉬 좌표계 기준의 값이 필요한 경우 `predict_to_df()`를 사용해 주십시오.
- 학습 데이터와 예측 대상 모두 **길이 방향 = Y축, 폭 방향 = X축, 두께 방향 = Z축**, 같은 길이 단위로 준비해 주십시오. 새로운 유형의 형상에는 해당 형상의 해석 데이터로 재학습(또는 미세 조정)하는 것을 권장합니다.

### 재학습 후 확인 권장 사항
- 검증용 샘플(Moldflow 해석 결과 보유)에서 기존 모델 대비 예측 정확도를 비교해 주십시오. 비교 시에는 `predict_to_df()`의 결과를 `deflection.csv`와 같은 좌표계로 비교할 수 있습니다.
- **같은 제품을 0 / 90 / 180 / 270도 회전한 샘플**을 예측했을 때, 결과가 일관되게 나오는지 확인해 주십시오.
  - `predict_to_df()`의 X, Y 성분은 각 샘플의 메쉬 좌표계 기준이므로, 회전 각도만큼 회전된 값으로 출력됩니다. Z 성분과 변형의 크기는 회전 각도와 관계없이 거의 동일해야 합니다.
  - 예측 전에, 전처리가 올바른지 다음 명령으로 확인할 수 있습니다. 첫 번째 폴더를 기준으로 좌표를 비교하고 (`OK`), 각 폴더의 학습용 변형 성분이 원래 좌표계로 정확히 복원되는지 (`back to original axes: OK`) 확인합니다. (노드 번호가 다른 메쉬는 `different mesh`로 표시됩니다.)
    ```bash
    python fix_y_direction_deflection.py <경로> --check-only --compare <샘플폴더_0도> <샘플폴더_90도> <샘플폴더_180도> <샘플폴더_270도>
    ```
- 예측 비교 시에는 서브샘플링이 무작위이므로 `np.random.seed(0)` 등으로 시드를 고정해 주십시오.

---

## 6. 문의

적용 중 오류 메시지가 발생하거나 검증이 통과하지 않는 경우, 스크립트의 **전체 출력 내용**을 함께 전달해 주시면 신속히 확인하겠습니다.
