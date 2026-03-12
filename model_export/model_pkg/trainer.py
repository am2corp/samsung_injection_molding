# %% ----------------------------------------
import typing as tp
from tqdm import tqdm
import pickle

import numpy as np
import jax
import jax.numpy as jnp

import optax

from model_pkg.ij_types import (
    Array, Shape, 
    PredFn, ParamsDict, 
    Loss_fn, Loss,
    BatchData,
)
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
class BaseTrainer:
    def __init__(
        self,
        pred_fn: PredFn,
        optimizer: Optimizer,
        loss_fn: Loss_fn,
        params_dir: tp.Optional[str] = None,
        params_name: tp.Optional[str] = None,
        compiler: tp.Optional[tp.Callable] = None
    ):
        self.pred_fn = pred_fn
        self.optimizer = optimizer
        self.base_loss_fn = loss_fn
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
        pred = self.pred_fn(
            params,
            batch
        )
        loss = self.base_loss_fn(pred, batch.gt)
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
        for inputs, gt in test_ds:
            loss = self.test_step(params,inputs,gt)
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