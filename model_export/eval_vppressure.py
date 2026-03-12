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
import pickle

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
# Util class / functions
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

def visualize_vp_pressure(batch: ij.base_data.FilltimeBatchData,
                        pred: tp.Optional[ij_types.Array] = None,
                        unscaling_pred: tp.Callable = lambda x : jnp.exp(x) - 1):


    pos = batch.node_position[0]
    vpp = batch.vp_pressure

    cmax = np.max(vpp)

    sc_batch = go.Scatter3d(
        x=pos[:,0],
        y=pos[:,1],
        z=pos[:,2],
        mode = 'markers',
        marker=dict(size=2,
                    color=vpp.flatten(),
                    colorscale='Plasma',
                    colorbar=dict(thickness=20,orientation='h',
                                  tickvals = np.linspace(start=0,stop=cmax,num=5)), #np.linspace(start=0,stop=np.max(vpp),num=10))),
                    cmin=0,
                    cmax=cmax),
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
                    colorscale='Plasma',
                    colorbar=dict(thickness=20,orientation='h',
                                  tickvals = np.linspace(start=0,stop=cmax,num=5)),
                    cmin=0,
                    cmax=cmax),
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
# Data setting
if __name__ == "__main__":

    PARAMS_PATH = "/home/workspace/samsung_2025/vp_pressure_poc_results/params/vp_pressure_POC_best.pkl"
    NODE_SIZE = 50_000
    UNSCALING_FN = lambda x: jnp.exp(x) - 1
    # UNSCALING_FN = lambda x: x*1e7

    sample_paths = glob.glob("/home/data/samsung/data_for_learning/*.sdy")
    test_names = [
                    "012_65du7000_16_150_tr1_680cc_valve_30s.sdy",
                    "020_65du7000_16_160_tr1_680cc_valve_20s_gatenode_delay05_p20.sdy",
                    "33_65du7000_15_150_633cc_valve_00s_gatenode_delay05_p20.sdy"
                ]

    with open(PARAMS_PATH ,'rb') as f:
        params = pickle.load(f)

    vp_pred_fn = VPPressurePredFn()

    ds = [
            ij.Data['cover_rear'].filltime.for_train(sample_path=p).to_batch(use_tfds=False,
                                                                            batched_node_size=NODE_SIZE) 
            for p in tqdm(sample_paths)
        ]

    figs_train = list()
    figs_test = list()
    errors = list()
    test_idx = list()

    #%%
    # Evaluation lopp
    print("Plotting and saving figs...")
    for i, (path,batch) in tqdm(enumerate(zip(sample_paths,ds)),total=len(ds)):

        pred = vp_pred_fn(params,batch)

        fig = visualize_vp_pressure(batch=batch,
                                    pred=pred,
                                    unscaling_pred=UNSCALING_FN)
        
        error = get_error(batch=batch,
                          pred=pred,
                          unscaling_pred=UNSCALING_FN)
        
        name = path.split('/')[-1]

        fig.add_annotation(x=0.5,y=0.1,
                            text="Error: {:.5f}".format(error),
                            showarrow=False)

        errors.append(error)

        if np.isin(name,test_names):
            figs_test.append(fig)
            test_idx.append(i)
            fig.write_html(f"/home/workspace/samsung_2025/vp_pressure_poc_results/evals/test_factor/{name}.html")
        else:
            figs_train.append(fig)
            fig.write_html(f"/home/workspace/samsung_2025/vp_pressure_poc_results/evals/train_factor/{name}.html")


    train_idx = list(set(np.arange(15)) - set(test_idx))
    print("Train error mean",(np.array(errors)[train_idx]).mean())
    print("Test error mean",(np.array(errors)[test_idx]).mean())