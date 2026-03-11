# %% ----------------------------------------
import typing as tp
from tqdm import tqdm
import pickle

import numpy as np
import jax
import jax.numpy as jnp

import optax

from injection_simulation.src.ij_types import (
    Array, Shape, 
    ParamsDict, 
    Loss_fn, Loss, Metric,
    Loss_fn_batch,
    Array_or_Pytree
)
from injection_simulation.src.data.dataset import BatchData as TempBatchData
from injection_simulation.src.data.dataset_filltime import FilltimeBatchData, FlowfrontBatchData
from injection_simulation.src.pkg_module_tuple import DataSet as base_dataset
# %% ----------------------------------------
BatchData = tp.Union[
    TempBatchData, FilltimeBatchData, FlowfrontBatchData, 
    base_dataset.DataSetPhoneFillTimeFull,
    base_dataset.DataSetClampForceSeq,
    base_dataset.DataSetPhoneDeflection
]
# %% ----------------------------------------
class TempPredFn(tp.Protocol):
    def __call__(
        self,
        params: ParamsDict,
        batch: BatchData,
        valve_mask: Array[float, Shape["time gate_idx 1"]]
    ) -> Array:
        pass
# %% ----------------------------------------
class FilltimePredFn(tp.Protocol):
    def __call__(
        self,
        params: ParamsDict,
        batch: BatchData
    ) -> Array:
        pass
# %% ----------------------------------------
PredFn = tp.Union[TempPredFn, FilltimePredFn]
# %% ----------------------------------------
def loss_fn_temp(
    pred: Array[float, Shape["time_pred elem_idx 1"]],
    gt: Array[float, Shape["1 elem_idx time_gt"]],
    is_added_time: Array[bool, Shape["time"]],
    mask_scale: float = 0.01
) -> Loss:
    gt_val = gt[0, ...] # (N,Tg)
    pred_val = pred[~is_added_time, :, 0].T # (N,Tg)
    mask = jnp.where(gt != 0, 1.0, 0.0) # (N,Tg)
    e1 = optax.squared_error(pred_val, gt_val)
    nom = jnp.sum(mask * jnp.abs(pred_val - gt_val))
    den = jnp.sum(mask)
    metric = nom / den
    e1 = jnp.sum(e1 * mask) + mask_scale * jnp.sum(e1 * (1-mask))
    return e1, metric
# %% ----------------------------------------
def loss_fn_filltime(
    pred: Array[float, Shape["batch node_idx 1"]],
    gt: Array[float, Shape["batch node_idx 1"]],
) -> Loss:
    B = pred.shape[0]
    diff = pred - gt
    diff = diff.reshape(B,-1)
    gt = gt.reshape(B,-1)
    
    num = jnp.linalg.norm(diff, axis=-1)
    den = jnp.linalg.norm(gt, axis=-1)
    err = jnp.mean(num / den)
    
    return err
# %% ----------------------------------------
Optimizer = optax.GradientTransformation
OptState = optax.OptState
# %% ----------------------------------------
def get_adamw(
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    *,
    clip_value: tp.Optional[float] = None,
    init_lr: float = 0.0,
    end_lr: float = 0.0,
    beta1: float = 0.9,
    beta2: float = 0.95,
    weight_decay: float = 0.1 
) -> Optimizer:
    
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=init_lr,
        peak_value=peak_lr,
        end_value=end_lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
    )
    
    if clip_value:
        adamw = optax.chain(
            optax.clip(clip_value),
            optax.adamw(
                learning_rate=schedule,
                b1=beta1,
                b2=beta2,
                weight_decay=weight_decay
            )
        )
        
    else:
        adamw = optax.adamw(
            learning_rate=schedule,
            b1=beta1,
            b2=beta2,
            weight_decay=weight_decay
        )
    
    return adamw
# %% ----------------------------------------
def get_adam(
    lr: float = 1e-4,
    grad_clip: float = 0.1
):
    return optax.chain(optax.clip(grad_clip), optax.adam(lr))
# %% ----------------------------------------
class BaseTrainer:
    def __init__(
        self,
        pred_fn: PredFn,
        optimizer: Optimizer,
        loss_fn: Loss_fn,
        gt_name: str,
        params_dir: tp.Optional[str] = None,
        params_name: tp.Optional[str] = None,
        compiler: tp.Optional[tp.Callable] = jax.jit
    ):
        self.pred_fn = pred_fn
        self.optimizer = optimizer
        self.base_loss_fn = loss_fn
        self.params_dir = params_dir
        self.params_name = params_name
        self.gt_name = gt_name
        if compiler is not None:
            self.train_step = compiler(self.train_step)
            self.test_step = compiler(self.test_step)

    def get_gt(self, batch: BatchData):
        return getattr(batch, self.gt_name)

    def loss_fn(
        self, 
        params: ParamsDict, 
        batch: BatchData
    ) -> Loss:
        pred = self.pred_fn(
            params,
            batch
        )
        loss = self.base_loss_fn(pred, self.get_gt(batch))
        return loss
    
    def train_step(
        self,
        params: ParamsDict,
        opt_state: OptState,
        batch: BatchData
    ) -> tp.Tuple[Loss, ParamsDict, OptState]:
        
        l, g = jax.value_and_grad(self.loss_fn)(params, batch)
        updates, opt_state = self.optimizer.update(g, opt_state, params)
        params = optax.apply_updates(params, updates)
        
        return l, params, opt_state

    def test_step(
        self, 
        params: ParamsDict, 
        batch: BatchData
    ) -> Loss:
        return self.loss_fn(params, batch)

    def train_epoch(
        self, 
        params: ParamsDict, 
        opt_state: OptState, 
        train_ds: tp.Sequence[BatchData]
    ) -> tp.Tuple[ParamsDict, OptState, Loss]:
        epoch_loss = list()
        pbar = tqdm(train_ds, ncols=70)
        pbar_update = lambda loss: pbar.set_postfix_str(f'- loss:{loss:.4e}')
        for batch in pbar:
            loss, params, opt_state = self.train_step(params, opt_state, batch)
            epoch_loss.append(loss)
            train_loss = np.mean(epoch_loss)
            pbar_update(train_loss)
        return params, opt_state, train_loss

    def test_epoch(
        self, 
        params: ParamsDict, 
        test_ds: tp.Sequence[BatchData]
    ) -> Loss:
        epoch_loss = list()   
        for batch in test_ds:
            loss = self.test_step(params, batch)
            epoch_loss.append(loss)
        test_loss = np.mean(epoch_loss)
        return test_loss

    def save_params(
        self, 
        params: ParamsDict, 
        save_path: str
    ):
        print(f'Saving parameter ({save_path=})')
        with open(save_path, 'wb') as f:
            pickle.dump(params, f)

    def fit(
        self, 
        train_ds: tp.Sequence[BatchData], 
        test_ds: tp.Sequence[BatchData], 
        params: ParamsDict, 
        opt_state: OptState, 
        epochs: int = 50
    ) -> ParamsDict:
        best_test_loss = 1e10
        for i in range(epochs):
            print(f"[Epoch: {i+1}/{epochs}] ".ljust(70,"-"))
            params, opt_state, train_loss = self.train_epoch(params, opt_state, train_ds)
            test_loss = self.test_epoch(params, test_ds)
            print(f">> Train Loss : {train_loss:.4e} | Test Loss : {test_loss:.4e}") 
            
            tot_loss = train_loss + test_loss
            if np.isnan(tot_loss):
                break
            if (self.params_name is not None) and (tot_loss < best_test_loss):
                best_test_loss = tot_loss
                self.save_params(params, f"{self.params_dir}/{self.params_name}_best.pkl")
        
        if self.params_name is not None:
            self.save_params(params, f"{self.params_dir}/{self.params_name}_last.pkl")
        
        return params
# %% ----------------------------------------
class FilltimeTrainer(BaseTrainer):
    def __init__(
        self,
        pred_fn: PredFn,
        optimizer: Optimizer,
        params_dir: tp.Optional[str] = None,
        params_name: tp.Optional[str] = None
    ):
        super().__init__(
            pred_fn=pred_fn,
            optimizer=optimizer,
            loss_fn=loss_fn_filltime,
            gt_name="filltime",
            params_dir=params_dir,
            params_name=params_name,
            compiler=jax.jit
        )

    def loss_fn(
        self, 
        params: ParamsDict, 
        batch: BatchData
    ) -> Loss:
        pred = self.pred_fn(
            params,
            batch
        )
        loss = self.base_loss_fn(pred, batch.filltime)
        return loss
# %% ----------------------------------------
class TempTrainer(BaseTrainer):
    def __init__(
        self,
        pred_fn: PredFn,
        peak_lr: float,
        warmup_epochs: int,
        tot_epochs: int,
        params_dir: tp.Optional[str] = None,
        params_name: tp.Optional[str] = None,
        mask_scale: float = 0.01
    ):
        self.epochs = tot_epochs
        optm = get_adamw(peak_lr=peak_lr, warmup_steps=warmup_epochs, total_steps=tot_epochs)
        super().__init__(
            pred_fn=pred_fn,
            optimizer=optm,
            loss_fn=loss_fn_temp,
            gt_name="gt_temperature",
            params_dir=params_dir,
            params_name=params_name,
            compiler=None
        )
        self.mask_scale = mask_scale
        self.grad_loss_fn = jax.grad(self.loss_fn, has_aux=True)
    
    def loss_fn(
        self, 
        params: ParamsDict, 
        batch: BatchData,
        valve_mask: Array[float, Shape["time gate_idx 1"]]
    ) -> tp.Tuple[Loss, Metric]:
        pred = self.pred_fn(
            params,
            batch,
            valve_mask
        )
        loss, metric = self.base_loss_fn(pred, batch.gt_temperature, batch.is_added_time, self.mask_scale)
        return loss, metric

    def train_step(
        self,
        params: ParamsDict,
        opt_state: OptState,
        batch: tp.Tuple[BatchData, Array[float, Shape["time gate_idx 1"]]]
    ) -> tp.Tuple[Metric, ParamsDict, OptState]:
        
        g, metric = self.grad_loss_fn(params, batch[0], batch[1])
        updates, opt_state = self.optimizer.update(g, opt_state, params)
        params = optax.apply_updates(params, updates)
        
        return metric, params, opt_state

    def test_step(
        self, 
        params: ParamsDict, 
        batch: tp.Tuple[BatchData, Array[float, Shape["time gate_idx 1"]]]
    ) -> Metric:
        loss, metric = self.loss_fn(params, batch[0], batch[1])
        return metric
    
    def fit(
        self, 
        train_ds: tp.Sequence[tp.Tuple[BatchData, Array[float, Shape["time gate_idx 1"]]]], 
        test_ds: tp.Sequence[tp.Tuple[BatchData, Array[float, Shape["time gate_idx 1"]]]], 
        params: ParamsDict, 
        opt_state: OptState
    ) -> ParamsDict:
        return super().fit(
            train_ds=train_ds,
            test_ds=test_ds,
            params=params,
            opt_state=opt_state,
            epochs=self.epochs
        )
# %% ----------------------------------------
class Trainer:
    def __init__(
        self,
        loss_fn: Loss_fn_batch,
        optimizer: Optimizer,
        params_dir: tp.Optional[str] = None,
        params_name: tp.Optional[str] = None,
        compiler: tp.Optional[tp.Callable] = jax.jit
    ):
        self.base_loss_fn = loss_fn
        self.optimizer = optimizer
        self.params_dir = params_dir
        self.params_name = params_name
        if compiler is not None:
            self.train_step = compiler(self.train_step)
            self.test_step = compiler(self.test_step)

    def loss_fn(
        self, 
        params: ParamsDict, 
        batch: BatchData
    ) -> Loss:
        loss = self.base_loss_fn(params, batch)
        return loss
    
    def train_step(
        self,
        params: ParamsDict,
        opt_state: OptState,
        batch: BatchData
    ) -> tp.Tuple[Loss, ParamsDict, OptState]:
        
        l, g = jax.value_and_grad(self.loss_fn)(params, batch)
        updates, opt_state = self.optimizer.update(g, opt_state, params)
        params = optax.apply_updates(params, updates)
        
        return l, params, opt_state

    def test_step(
        self, 
        params: ParamsDict, 
        batch: BatchData
    ) -> Loss:
        return self.loss_fn(params, batch)

    def train_epoch(
        self, 
        params: ParamsDict, 
        opt_state: OptState, 
        train_ds: tp.Sequence[BatchData]
    ) -> tp.Tuple[ParamsDict, OptState, Loss]:
        epoch_loss = list()
        pbar = tqdm(train_ds, ncols=70)
        pbar_update = lambda loss: pbar.set_postfix_str(f'- loss:{loss:.4e}')
        for batch in pbar:
            loss, params, opt_state = self.train_step(params, opt_state, batch)
            epoch_loss.append(loss)
            train_loss = np.mean(epoch_loss)
            pbar_update(train_loss)
        return params, opt_state, train_loss

    def test_epoch(
        self, 
        params: ParamsDict, 
        test_ds: tp.Sequence[BatchData]
    ) -> Loss:
        epoch_loss = list()   
        for batch in test_ds:
            loss = self.test_step(params, batch)
            epoch_loss.append(loss)
        test_loss = np.mean(epoch_loss)
        return test_loss

    def save_params(
        self, 
        params: ParamsDict, 
        save_path: str
    ):
        print(f'Saving parameter ({save_path=})')
        with open(save_path, 'wb') as f:
            pickle.dump(params, f)

    def fit(
        self, 
        train_ds: tp.Sequence[BatchData], 
        test_ds: tp.Sequence[BatchData], 
        params: ParamsDict, 
        opt_state: OptState, 
        epochs: int = 50
    ) -> ParamsDict:
        best_test_loss = 1e10
        for i in range(epochs):
            print(f"[Epoch: {i+1}/{epochs}] ".ljust(70,"-"))
            params, opt_state, train_loss = self.train_epoch(params, opt_state, train_ds)
            test_loss = self.test_epoch(params, test_ds)
            print(f">> Train Loss : {train_loss:.4e} | Test Loss : {test_loss:.4e}") 
            
            tot_loss = train_loss + test_loss
            if np.isnan(tot_loss):
                break
            if (self.params_name is not None) and (tot_loss < best_test_loss):
                best_test_loss = tot_loss
                self.save_params(params, f"{self.params_dir}/{self.params_name}_best.pkl")
        
        if self.params_name is not None:
            self.save_params(params, f"{self.params_dir}/{self.params_name}_last.pkl")
        
        return params