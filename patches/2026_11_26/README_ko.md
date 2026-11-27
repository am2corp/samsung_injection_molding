# 패치 안내: 180도 회전 시 예측 결과 불일치 수정 (fix_y_direction)

## 1. 개요

### 문제
PhoneFillTime 모델은 **스마트폰과 같은 막대(bar) 형태의 제품**을 대상으로 개발되었으며, **학습과 예측에 사용되는 모든 샘플에서 X, Y 좌표계가 동일하게 고정되어 있다고 가정**합니다. 즉, 제품의 길이 방향은 Y축, 폭 방향은 X축, 두께 방향은 Z축과 항상 같은 방식으로 일치해야 합니다. 다른 유형의 형상에서는 이러한 가정이 성립하지 않을 수 있습니다.

좌표계가 중요한 이유는 다음과 같습니다.
- **공간 그리드:** 모델은 X, Y, Z축에 정렬된 박스로 제품을 감싸고, 이를 **20 × 30 × 3 개의 셀 (X × Y × Z)** 로 나누어 제품 전체의 형상을 학습합니다. 이 그리드는 길이 = Y축, 폭 = X축, 두께 = Z축을 전제로 일부러 비대칭으로 설계되어 있으며, 제품과 함께 회전하지 않습니다.
- **절대 좌표 입력:** 모델은 각 노드의 X, Y, Z 위치를 입력으로 직접 사용하므로, 학습된 위치–충전 시간의 관계는 학습 시의 배치 방향에 묶여 있습니다.

전처리(`RawDataForPhoneFillTime._processing()`)는 이미 제품의 길이 방향이 Y축이 되도록 X/Y를 교환하고 (`_check_xy`), 러너 시작 노드를 X = 0, Y = 0으로 이동합니다 (`_center_to_start_node`). 이 처리로 0도와 90도, 180도와 270도 회전은 각각 같은 입력이 됩니다. 그러나 **180도 회전된 제품은 길이 방향은 같아도 Y축 방향이 반대**이므로, 그리드 상에서 제품의 앞뒤가 뒤바뀐 다른 입력으로 모델에 전달됩니다.

본 패치는 `_center_to_start_node` 바로 뒤에 `_fix_y_direction` 단계를 추가하여, **제품이 항상 러너 시작 노드의 +Y 쪽에 위치**하도록 합니다. 제품이 -Y 쪽에 있으면 Z축 기준으로 180도 회전합니다: (x, y) → (-x, -y). 이는 회전이며 대칭(미러)이 아니므로, 제품 형상과 러너 시작 노드 위치는 그대로 유지됩니다.

### 영향
- **같은 제품을 180도 회전하면 충전 시간(filltime) 예측 결과가 달라집니다.** 패치 후에는 0 / 90 / 180 / 270도 회전된 같은 제품이 모두 동일한 입력으로 처리됩니다.
- 학습 시에도 같은 전처리가 사용되므로, **기존에 학습된 모델은 +Y 쪽과 -Y 쪽 제품이 섞인 데이터로 학습되었습니다.**
- 제품이 러너 시작 노드의 양쪽에 걸쳐 있어 방향을 판단할 수 없는 경우 (|평균 Y| ≤ Y 방향 길이의 10%), 좌표는 변경되지 않고 경고가 표시됩니다. (4-3 참조)
- **임의 각도 회전** (예: 30도, 70도) 및 **좌우 대칭(미러) 형상**은 본 패치의 대상이 아닙니다. 임의 각도로 회전된 제품은 그리드가 제품에 맞지 않게 되어 (빈 셀 증가, 해상도 저하) 결과가 달라지며, 이에 대한 자동 정렬은 본 모델의 기존 범위를 벗어나는 기능이므로 필요 시 별도 지원으로 협의해 주십시오.

### 대상 파일
```
injection_simulation/src/pkg_module_tuple/RawData/PhoneFillTime/RawDataForPhoneFillTime_df.py
```
함수: `_processing()` (1줄 추가), `_fix_y_direction()` (신규 메서드)

### 제공 파일
| 파일 | 설명 |
|---|---|
| `fix_y_direction.py` | 자동 패치 + 자가 검증 스크립트 |
| `README_ko.md` | 본 안내서 |

---

## 2. 사전 준비

- 프로젝트를 실행하는 **Python 환경** (numpy, pandas 등이 설치된 환경)에서 실행해 주십시오.
  - 패치 적용 자체는 Python 표준 라이브러리만 사용합니다.
  - 적용 후 자가 검증 단계에서 프로젝트 모듈을 불러오므로 프로젝트 환경이 필요합니다.
- git은 필요하지 않습니다.
- 스크립트가 자동으로 백업을 만들지만, 가능하면 프로젝트 전체를 별도로 백업해 두시기를 권장합니다.
- 본 패치는 2026_11_19 패치(`fix_grid_mapping`)와 다른 파일을 수정하므로, 적용 순서는 상관없습니다.

> 시스템에 따라 `python` 대신 `python3` 명령을 사용해 주십시오.

---

## 3. 적용 방법

`<경로>`에는 프로젝트 폴더(또는 `injection_simulation` 폴더), 혹은 대상 파일의 경로를 직접 지정할 수 있습니다. 폴더를 지정하면 스크립트가 대상 파일을 자동으로 찾습니다.

### 3-1. 미리 보기 (파일 변경 없음)
```bash
python fix_y_direction.py <경로> --dry-run
```
변경될 코드를 화면에 표시만 하고, 파일은 수정하지 않습니다.

### 3-2. 패치 적용
```bash
python fix_y_direction.py <경로>
```

정상 적용 시 출력 예:
```
Target:  .../RawDataForPhoneFillTime_df.py
Patched: .../RawDataForPhoneFillTime_df.py
Backup:  .../RawDataForPhoneFillTime_df.py.bak_before_y_direction
Self-check PASSED: 0/90/180/270 degree rotations give identical coordinates
```

### 3-3. 검증만 실행
```bash
python fix_y_direction.py <경로> --check-only
```
파일을 수정하지 않고, 현재 코드가 올바르게 동작하는지만 확인합니다. (패치 전에는 `FAILED`, 패치 후에는 `PASSED`가 표시됩니다.)

---

## 4. 출력 메시지 안내

| 메시지 | 의미 | 조치 |
|---|---|---|
| `Patched` + `Self-check PASSED: 0/90/180/270 degree rotations give identical coordinates` | 정상 적용 및 검증 완료 | 5장(재학습)으로 진행 |
| `Already patched (the fix is present)` | 이미 수정이 반영된 파일 | 조치 불필요 (파일 변경 없음) |
| `ERROR: expected exactly 1 ...` 또는 `ERROR: the call to _center_to_start_node was not found ...` | 파일이 배포 당시 버전과 달라 자동 적용 불가 | **파일은 변경되지 않았습니다.** 4-1의 수동 적용 방법을 따라 주십시오 |
| `ERROR: the fix is only partly present ...` | 수정의 일부만 반영된 상태 (메서드 또는 호출 누락) | **파일은 변경되지 않았습니다.** 4-1과 비교하여 누락된 부분을 추가해 주십시오 |
| `ERROR: backup already exists ...` | 이전 실행에서 만든 백업 파일이 존재 | 백업 파일을 다른 곳으로 옮긴 후 다시 실행 |
| `Self-check SKIPPED` | 프로젝트 모듈을 불러오지 못함 (환경 문제) | 프로젝트 Python 환경에서 `--check-only`로 다시 검증 |
| `Self-check FAILED` | 수정이 올바르게 반영되지 않음 | 4-1의 수동 적용 내용과 비교 후 문의 |
| `UserWarning: Product lies on both sides of the start node along Y ...` (학습/예측 중) | 제품이 러너 시작 노드의 양쪽에 걸쳐 있어 방향을 판단할 수 없음. 좌표는 변경되지 않음 | 오류가 아님. 4-3 참조 |

### 4-1. 수동 적용 방법 (자동 적용이 거부된 경우)

대상 파일에서 다음 **두 곳**을 수정해 주십시오. (줄 번호는 환경마다 다를 수 있으므로, 코드 내용으로 찾아 주십시오.)

**① `_processing()` 함수:** `cls._center_to_start_node(...)` 호출 바로 다음에 1줄을 추가합니다.

**수정 전:**
```python
        coordinates = cls._center_to_start_node(
            element_1d_df=element_1d_processor.df,
            coordinates_df=coordinates,
            edges_df=edges,
        )
        element_1d_processor.merge_with_coordinates(coord_df=coordinates)
```

**수정 후:** (들여쓰기 유지)
```python
        coordinates = cls._center_to_start_node(
            element_1d_df=element_1d_processor.df,
            coordinates_df=coordinates,
            edges_df=edges,
        )
        coordinates = cls._fix_y_direction(coordinates_df=coordinates, edges_df=edges)
        element_1d_processor.merge_with_coordinates(coord_df=coordinates)
```

**② 새 메서드 추가:** `def _center_to_start_node(` 위의 `@classmethod` 바로 앞에 다음 메서드를 추가합니다. (클래스 내부 들여쓰기 유지)
```python
    @classmethod
    def _fix_y_direction(
        cls,
        coordinates_df: pd.DataFrame,
        edges_df: pd.DataFrame,
        ambiguity_ratio: float = 0.1,
    ) -> pd.DataFrame:
        """
        Resolve the 180-degree ambiguity left by _check_xy (which only puts the length along Y).
        Must run after _center_to_start_node (start node at X=0, Y=0).

        Convention: the product lies on the +Y side of the start node.
        If the product centroid is clearly on the -Y side, rotate 180 degrees around Z: (x, y) -> (-x, -y).
        If |mean Y| <= ambiguity_ratio * (Y extent), the direction cannot be decided reliably:
        coordinates are kept unchanged and a warning is raised.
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
            return coordinates_df

        if mean_y < 0:
            coordinates_df = coordinates_df.copy()
            coordinates_df[["X", "Y"]] = -coordinates_df[["X", "Y"]]

        return coordinates_df

```

수정 후 다음 명령으로 검증해 주십시오. `Self-check PASSED: 0/90/180/270 degree rotations give identical coordinates`가 표시되면 정상입니다.
```bash
python fix_y_direction.py <경로> --check-only
```

### 4-2. 되돌리기

백업 파일로 원본을 덮어쓰면 패치 전 상태로 복구됩니다.
```bash
cp RawDataForPhoneFillTime_df.py.bak_before_y_direction RawDataForPhoneFillTime_df.py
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
- 좌표는 **변경되지 않고** 기존과 동일하게 처리됩니다. 즉, 해당 제품에 대해서는 패치 전과 같은 상태입니다.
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
| Phone 충전 시간 (filltime) | `main_filltime_phone.py` (`init_filltime_phone.py`) |

주의 사항:
- 패치된 코드에는 **재학습된 체크포인트만** 사용해 주십시오. 기존 체크포인트와 혼용하지 마십시오.
- 반대로, 기존 체크포인트를 계속 사용해야 하는 환경에서는 재학습이 완료될 때까지 패치 적용을 보류해 주십시오.
- 2026_11_19 패치(`fix_grid_mapping`)도 재학습이 필요합니다. 아직 적용하지 않으셨다면, **두 패치를 모두 적용한 후 한 번에 재학습**해 주십시오.
- 본 패치는 Phone 충전 시간(filltime) 모델에만 적용됩니다. Phone 변형(deflection) 모델의 전처리는 변경되지 않습니다.
- 전처리된 좌표는 모델 입력용 좌표계입니다. -Y 쪽에 있던 제품은 180도 회전된 상태로 처리되므로, 전처리된 좌표로 결과를 시각화하면 원래 CAD 배치와 180도 다르게 보일 수 있습니다. 충전 시간 값은 노드 번호로 연결되어 있으므로 결과 값 자체에는 영향이 없습니다.
- 학습 데이터와 예측 대상 모두 **길이 방향 = Y축, 폭 방향 = X축, 두께 방향 = Z축**, 같은 길이 단위로 준비해 주십시오. 새로운 유형의 형상에는 해당 형상의 해석 데이터로 재학습(또는 미세 조정)하는 것을 권장합니다.

### 재학습 후 확인 권장 사항
- 검증용 샘플(Moldflow 해석 결과 보유)에서 기존 모델 대비 예측 정확도를 비교해 주십시오.
- **같은 제품을 0 / 90 / 180 / 270도 회전한 샘플**을 예측했을 때, 제품 노드의 충전 시간 결과가 거의 동일하게 나오는지 확인해 주십시오. 패치 전에는 180도 회전 시 결과가 달라질 수 있었습니다.
  - 예측 전에, 전처리 후 좌표가 일치하는지 다음 명령으로 확인할 수 있습니다. 첫 번째 폴더를 기준으로 비교하며, 각 폴더에 `OK`가 표시되면 정상입니다. (노드 번호가 다른 메쉬는 `different mesh`로 표시됩니다.)
    ```bash
    python fix_y_direction.py <경로> --check-only --compare <샘플폴더_0도> <샘플폴더_90도> <샘플폴더_180도> <샘플폴더_270도>
    ```
- 예측 비교 시에는 서브샘플링이 무작위이므로 `np.random.seed(0)` 등으로 시드를 고정해 주십시오.

---

## 6. 문의

적용 중 오류 메시지가 발생하거나 검증이 통과하지 않는 경우, 스크립트의 **전체 출력 내용**을 함께 전달해 주시면 신속히 확인하겠습니다.
