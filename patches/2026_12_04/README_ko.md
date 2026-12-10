# Phone 충전 시간 모델 학습 코드 수정 안내

Phone 충전 시간 모델을 새로 학습하면 예측값이 실제보다 약 10배 작게 나오는 문제가 확인되었습니다. 아래와 같이 **두 줄을 삭제**해 주십시오.

## 수정 위치

- 파일: `injection_simulation/src/model.py`
- 클래스: `PhoneFilltimePredictor`
- 함수: `mse()` (660번째 줄 부근)

## 수정 내용

`-`로 표시된 두 줄만 삭제해 주십시오. 바로 아래의 `runner_gt`, `prod_gt` 줄은 **그대로 유지**해야 합니다.

```diff
     def mse(
         self, 
         pred: tp.Tuple[ijt.Array[float, ijt.Shape["n_runner 1"]],ijt.Array[float, ijt.Shape["n_product 1"]]],
         gt: tp.Tuple[ijt.Array[float, ijt.Shape["n_runner 1"]],ijt.Array[float, ijt.Shape["n_product 1"]]],
     ) -> ijt.Array[float, ijt.Shape[""]]:
         
         runner_pred, prod_pred = pred     
         
-        runner_pred = runner_pred * (1/self.scaler)
-        prod_pred = prod_pred * (1/self.scaler)
         runner_gt = gt[0].flatten() * (1/self.scaler)
         prod_gt = gt[1].flatten() * (1/self.scaler)
 
         runner_loss = jnp.sqrt(jnp.mean(jnp.square(runner_pred.flatten() - runner_gt), axis=-1))
         prod_loss = jnp.sqrt(jnp.mean(jnp.square(prod_pred.flatten() - prod_gt),axis=-1))
 
         return runner_loss + prod_loss
```

## 재학습 안내

- **예측값이 약 10배 작게 나오는 모델:** 코드 수정 후 재학습이 필요합니다.
- **정상적으로 예측되는 기존 모델:** 재학습 없이 그대로 사용하시면 됩니다.

## 확인 요청

양측 코드가 동일한지 확인할 수 있도록, 수정하신 `model.py` 파일을 회신해 주시면 감사하겠습니다.
