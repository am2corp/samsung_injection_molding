# %% ----------------------------------------
SAMPLE_NAME = "008_65du7000_16_130_tr1_680cc.sdy"
SAMPLE_DIR = '/home/data/samsung/data_for_learning/cover_rear'
MODEL_NAME = "03_filltime_cover_rear_distfeatures"
GIF_SAVE_DIR = f"./visualize_results/{MODEL_NAME}_{SAMPLE_NAME}"
# %% ----------------------------------------
import os, sys
sys.path.append('/home/code/samsung_export_release_split_2026/model_export')
sys.path.append('/home/code/samsung_export_release_split_2026/samsung_release')

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import injection_simulation as ij

import pandas as pd
from tqdm import tqdm
#%%
from model_pkg.filltime_model import MoMoEGNOTwDist2Gate, ArgMoMoEGating

#%%
import jax
import jax.numpy as jnp

import glob

import optax

#%%
jax.config.update("jax_debug_nans", True)
jax.config.update("jax_debug_infs", True)

#%%
# 1. Data processing
batch:ij.base_data.FilltimeBatchData = ij.Data.cover_rear.filltime.for_train(
    sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}"
).to_batch(with_features=True)

#%%
model = MoMoEGNOTwDist2Gate(
    num_blocks=8,
    features=128,
    num_heads=8,
    num_cross=1,
    out_dims=1,
    cf_max_freq=2**8,
    gating_arg=ArgMoMoEGating(
        features=64,
        max_freq=2**8,
        depth_expert=4,
        depth_moe=4,
        num_expert=16,
        num_moe=8,
        top_k_expert=8,
        top_k_moe=4,
        num_cross_expert=1,
        num_cross_moe=1
    )
)

#%%
path_ls = sorted(glob.glob('/home/data/samsung/data_for_learning/cover_rear/*.sdy'))
train_paths = path_ls[:10]
test_paths = path_ls[10:11]

#%%
params = model.init(jax.random.PRNGKey(0),
                node_position=batch.node_position,      
                properties=batch.properties,            
                gates=batch.gates,
                density=batch.density, 
                init_dist=batch.init_dist, 
                    )

#%%
train_ds = list()
for p in tqdm(train_paths):
    try:
        train_ds.append(ij.Data.cover_rear.filltime.for_train(sample_path=p).to_batch(batched_node_size=5000,with_features=True))
    except Exception as e:
        print(f"Error for {p}\n",e)
        pass

#%%
test_ds = list()
for p in tqdm(test_paths):
    try:
        test_ds.append(ij.Data.cover_rear.filltime.for_train(sample_path=p).to_batch(batched_node_size=5000,with_features=True))
    except Exception as e:
        print(f"Error for {p}\n",e)
        pass

#%%
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(learning_rate=1e-4)
)

#%%
def rel_l2(
        pred,
        gt,
    ):
    
        B = pred.shape[0]
        diff = pred - gt
        diff = diff.reshape(B,-1)
        gt = gt.reshape(B,-1)
        
        num = jnp.linalg.norm(diff, axis=-1)
        den = jnp.linalg.norm(gt, axis=-1)
        err = jnp.mean(num / den)
        
        return err

def loss_fn(
    params,
    batch:ij.base_data.FilltimeBatchData,
):
    
    pred = model.apply(params, 
                    node_position=batch.node_position,      
                properties=batch.properties,            
                gates=batch.gates,
                density=batch.density, 
                init_dist=batch.init_dist, ) # (b,N,1)
    gt = batch.filltime # (b,N,1)

    return rel_l2(pred=pred, gt=gt)

#%%
trainer = ij.train_utils.Trainer(
    loss_fn=loss_fn,
    optimizer=optimizer,
    params_dir='/home/code/samsung_export_release_split_2026/samsung_release/test_scripts/test_results/',
    params_name="trian_test_cr_filltime"
)

new_params = trainer.fit(
    train_ds, test_ds, params, 
    opt_state=optimizer.init(params),
    epochs=1
)
#%%
