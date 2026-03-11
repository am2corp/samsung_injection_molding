#%%

import os

import numpy as np

import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState

import pickle
from functools import partial
import random
from tqdm import tqdm
import logging

from typing import Any
import typing as tp

Batch = Any # Type which be handled by Jax-Pytree (array, tuple, list, dict etc.)

pytree = tp.Union[tp.Dict,tp.List,tp.NamedTuple]

#%%
def loss_fn_prototype(params: tp.Dict[str,Any],
                    batch:Batch) -> float:
    pass

#%%
def creat_train_step_fn(
    loss_fn:tp.Callable[[tp.Dict,Batch],float],
) -> tp.Callable[[TrainState,Batch],tp.Tuple[TrainState, jax.Array, jax.Array]]:
    
    @jax.jit
    def train_step(state: TrainState,
                    batch:Batch,
                )->tp.Tuple[TrainState, jax.Array, jax.Array]:
        
        grad_fn = jax.value_and_grad(loss_fn,argnums=0)
        loss, grads = grad_fn(state.params,
                            batch)
        new_state = state.apply_gradients(grads=grads)
        return new_state, loss, grads

    return train_step

#%%
def train_epoch(
        train_step:tp.Callable,
        train_batches: tp.Iterable[Batch],
        state:TrainState,
        use_tqdm: bool = False
) -> tp.Tuple[float,TrainState]:
    
    running_loss = list()

    pbar = train_batches
    if use_tqdm:
        pbar = tqdm(train_batches,ncols=100)

    for b in pbar:

        state, l, grads = train_step(state,b)
        running_loss.append(l.item())

        loss_epoch = np.mean(running_loss)

        if use_tqdm:
            pbar.set_postfix({"Train Loss": "{:.4f}".format(loss_epoch)})

    return loss_epoch, state

#%%
def train_on_dataset(
        loss_fn: tp.Callable,
        state_init: TrainState,
        train_batches: tp.Iterable[Batch],
        epochs:int,
        result_dir:str = 'train_results',
        test_batches:tp.Iterable[Batch] | None = None,
        logger: logging.Logger | None = None,
        return_params: bool = False
) -> None:

    os.makedirs(result_dir, exist_ok=True)     

    if result_dir[-1]=='/':
        result_dir = result_dir[:-1]

    if logger is None:
        logger = logging.getLogger(__name__)
        logging.basicConfig(filename=f'{result_dir}/training.log',
                            encoding='utf-8',
                            level=logging.INFO,
                            format='%(asctime)s - %(levelname)s - %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')

    if test_batches is None:
        test_batches = train_batches

    Batch = next(iter(train_batches)).__class__

    train_step = creat_train_step_fn(loss_fn)

    # Training
    state = state_init

    logger.info(">> Running first epoch")
    random.shuffle(train_batches)
    loss_epoch, state = train_epoch(train_step=train_step,
                                train_batches=train_batches,
                                state=state,
                                use_tqdm=True)

    loss_fn_params = partial(loss_fn,state.params)
    logger.info(">>Computing Test Loss")
    loss_test = jax.tree_util.tree_map(loss_fn_params,
                        test_batches,
                        is_leaf=lambda x: isinstance(x,Batch))
    loss_test = np.mean(loss_test)
    logger.info(">>First Epoch Train loss = {:.4f} | Test Loss = {:.4f}".format(
                                                                loss_epoch,
                                                                loss_test))

    pbar = tqdm(range(1,epochs),ncols=100)
    min_loss = 100
    min_test_loss = 100

    stop_train_trigger = False

    for e in pbar:

        random.shuffle(train_batches)

        loss_epoch, state = train_epoch(state=state,
                                        train_step=train_step,
                                        train_batches=train_batches,
                                        use_tqdm=False)

        loss_fn_params = partial(loss_fn,state.params)
        loss_test = jax.tree_util.tree_map(loss_fn_params,
                            test_batches,
                            is_leaf=lambda x: isinstance(x,Batch))
        loss_test = np.mean(loss_test)

        pbar.set_postfix({"Train Loss": "{:.4f}".format(loss_epoch),
                        "Test Loss": "{:.4f}".format(loss_test)})
        
        logger.info(">> {:d} Train loss = {:.4f} | Test Loss = {:.4f}".format(
                                                                e,
                                                                loss_epoch,
                                                                loss_test))

        if jnp.isnan(loss_epoch).any():
            stop_train_trigger = True

        if loss_epoch < min_loss:
            
            with open(f'{result_dir}/params_best_train.pkl','wb') as f:
                pickle.dump(state.params,
                            f)
            min_loss = loss_epoch
            logger.info(">>Saving best train params")

        if loss_test < min_test_loss:
            with open(f'{result_dir}/params_best_test.pkl','wb') as f:
                pickle.dump(state.params,
                            f)
            logger.info(">>Saving best test params")

            min_test_loss = loss_test

        if stop_train_trigger:
            break

    last_params_path = f'{result_dir}/params_last.pkl'
    logger.info(f">> Saving Last params: {last_params_path}")
    with open(last_params_path,'wb') as f:
        pickle.dump(state.params,f)

    if return_params:
        return state.params

#%%
def create_batches_pytree(
        samples: tp.List[Batch],
        batch_size: int = 4
) -> tp.List[tp.List[Batch]]:
    
    batches_pytree = list()
    batch = list()

    for i,s in enumerate(samples):
        batch.append(s)

        if (i+1)%batch_size == 0:
            batches_pytree.append(batch)
            batch = list()

    if len(batch) != 0:
        batches_pytree.append(batch)

    return batches_pytree           

# %%

        