# %% ------------------------------
import logging
logging.basicConfig(filename="/home/workspace/samsung_2025/vp_pressure_poc_results/train_jit.log", level=logging.INFO)
logging.getLogger("jax").setLevel(logging.INFO)

from jax import __version_info__
from jax.experimental.compilation_cache import compilation_cache as cc
relase_v, major_v, minor_v = __version_info__

print(f"{minor_v=}")
if minor_v > 25:
    cc.set_cache_dir("/home/workspace/samsung_2025/vp_pressure_poc_results/compil_cache")
else: 
    cc.initialize_cache("/home/workspace/samsung_2025/vp_pressure_poc_results/compil_cache")
# %% ----------------------------------------
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import glob

import typing as tp
import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm import tqdm

import plotly.graph_objects as go

import injection_simulation as ij
from injection_simulation.src.train_utils.trainer import FilltimePredFn
from injection_simulation.src import ij_types
from injection_simulation.src.train_utils.trainer import BaseTrainer, get_adam

from model_pkg import filltime_model

# %% ----------------------------------------
# FillTime Base model
num_heads = 8
model = filltime_model.MoMoEGNOT(
    num_blocks=8,
    features=128,
    num_heads=num_heads,
    num_cross=1,
    out_dims=1,
    cf_max_freq=2**8,
    gating_arg=filltime_model.ArgMoMoEGating(
        features=64,
        max_freq=2**8,
        depth_expert=4,
        depth_moe=4,
        num_expert=16,
        num_moe=num_heads,
        top_k_expert=8,
        top_k_moe=4,
        # num_cross_expert=2,
        num_cross_expert=1,
        num_cross_moe=1
    )
)

#%%
# Utililty methods/class
class VPPressurePredFn(FilltimePredFn):
    def __call__(
        self,
        params: ij.types.ParamsDict,
        batch: ij.base_data.FilltimeBatchData,
    ) -> ij.types.Array:
        return model.apply(params,
            node_position=batch.node_position,
            properties=batch.properties,
            gates=batch.gates,
            density=batch.density
            )

#%%
def init_data(batch_data: ij.base_data.FilltimeBatchData):

    input_blank = ij.base_data.FilltimeBatchData(
        node_position=np.zeros_like(batch_data.node_position),
        properties=np.zeros_like(batch_data.properties),
        gates=np.zeros_like(batch_data.gates),
        density=np.zeros_like(batch_data.density)

    )

    return (input_blank, np.zeros_like(batch_data.vp_pressure))

#%%
class VPPressure_loss_fn(ij_types.Loss_fn):

    def __init__(self,
                 vp_pressure_scaling: tp.Union[str,float]='log_scale'):
        super().__init__()

        if vp_pressure_scaling == 'log_scale':
            self.scale = lambda x: jnp.log(x+1)

        elif isinstance(vp_pressure_scaling,float):
            self.scale = lambda x: x*vp_pressure_scaling

        else:
            NotImplementedError("Scale must be \'log-sclae\' or a float.")

    def __call__(self: ij_types.Array,
                 pred: ij_types.Array,
                 gt) -> jax.Array:

        gt = self.scale(gt)
        B = pred.shape[0]
        diff = pred - gt
        diff = diff.reshape(B,-1)
        gt = gt.reshape(B,-1)
        
        num = jnp.linalg.norm(diff, axis=-1)
        den = jnp.linalg.norm(gt, axis=-1)
        err = jnp.mean(num / den)

        return err

def visualize_vp_pressure(batch: ij.base_data.FilltimeBatchData,
                        pred: tp.Optional[ij_types.Array] = None,
                        unscaling_pred: tp.Callable = lambda x : jnp.exp(x) - 1):


    pos = batch.node_position[0]
    vpp = batch.vp_pressure

    sc_batch = go.Scatter3d(
        x=pos[:,0],
        y=pos[:,1],
        z=pos[:,2],
        mode = 'markers',
        marker=dict(size=2,
                    color=vpp.flatten(),
                    colorbar=dict(thickness=20,orientation='h')),
        name="GT"
    )

    scs = list()
    scs.append(sc_batch)

    if isinstance(pred, (np.ndarray, jax.Array)):

        pred = unscaling_pred(pred)

        sc_pred = go.Scatter3d(
        x=pos[:,0],
        y=pos[:,1],
        z=pos[:,2],
        mode = 'markers',
        marker=dict(size=2,
                    color=pred.flatten(),
                    colorbar=dict(thickness=20,orientation='h')),
        name="Predict"
        )

        scs.append(sc_pred)

    return go.Figure(scs,layout=dict(scene=dict(aspectmode = 'data')))

def get_error(batch: ij.base_data.FilltimeBatchData,
              pred: ij_types.Array,
              unscaling_pred: tp.Callable = lambda x : jnp.exp(x) - 1):
    
    pred = unscaling_pred(pred)
    gt = batch.vp_pressure

    B = pred.shape[0]
    diff = pred - gt
    diff = diff.reshape(B,-1)
    gt = gt.reshape(B,-1)
    
    num = jnp.linalg.norm(diff, axis=-1)
    den = jnp.linalg.norm(gt, axis=-1)
    err = jnp.mean(num / den)

    return err

#%%
if __name__ == "__main__":

    sample_dir = '/home/data/samsung/data_for_learning'
    sample_paths = glob.glob(f"{sample_dir}/*.sdy")

    # Training setting
    epochs = 300
    tx_fn, lr, grad_clip = optax.adam, 1e-4, 0.1
    node_size = 10_000

    np.random.seed(3)
    test_paths = np.random.choice(sample_paths,size=3) # train/test=(0.8/0.2)=(12/3)
    train_paths = list(set(sample_paths) - set(test_paths))

    #%%
    train_ds = [
        ij.Data['cover_rear'].filltime.for_train(sample_path=p).to_batch(use_tfds=False,
                                                                         batched_node_size=node_size) 
        for p in tqdm(train_paths)
    ]

    test_ds = [
        ij.Data['cover_rear'].filltime.for_train(sample_path=p).to_batch(use_tfds=False,
                                                                         batched_node_size=node_size) 
        for p in tqdm(test_paths)
    ]

    inputs, output = init_data(batch_data=train_ds[0])

    params = model.init(jax.random.PRNGKey(0),
                        node_position=inputs.node_position,
                        properties=inputs.properties,
                        gates=inputs.gates,
                        density=inputs.density)

    #%%
    vp_pred_fn = VPPressurePredFn()
    output_blank = vp_pred_fn(params,inputs)

    # loss_fn = VPPressure_loss_fn(vp_pressure_scaling='log_scale')
    loss_fn = VPPressure_loss_fn(vp_pressure_scaling=1e-7)

    optimizer = get_adam(lr=lr,
                         grad_clip=grad_clip)

    #%%
    trainer=BaseTrainer(pred_fn=vp_pred_fn,
                        gt_name="vp_pressure",
                        loss_fn=loss_fn,
                        params_name="vp_pressure_POC_factor_scale",
                        params_dir="/home/workspace/samsung_2025/vp_pressure_poc_results/params",
                        optimizer = optimizer
                        )

    #%%
    params = trainer.fit(train_ds=train_ds,
                test_ds=test_ds,
                params=params,
                opt_state=trainer.optimizer.init(params),
                epochs=epochs)
    
    #%%
    # Evaluation 

    evals_dir = "/home/workspace/samsung_2025/vp_pressure_poc_results/evals"

    # unscaling_pred = lambda x: jnp.exp(x) - 1
    unscaling_pred = lambda x: x*1e7

    for i, (batch, name) in enumerate(zip(test_ds, test_paths)):

        name = name.split('/')[-1]

        pred = vp_pred_fn(params,batch)

        error = get_error(batch=batch,
                          pred=pred,
                          unscaling_pred=unscaling_pred)

        fig = visualize_vp_pressure(batch=batch,
                                    pred=pred)
        fig.add_annotation(x=0.5,y=0.1,
                           text="Error: {:.5f}".format(error),
                           showarrow=False)
        
        fig.write_html(f"{evals_dir}/{name}.html")

        print(f"Error on test sample {i+1}: {error}")