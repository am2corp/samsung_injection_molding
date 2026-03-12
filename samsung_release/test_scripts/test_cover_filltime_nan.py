# %% ----------------------------------------
SAMPLE_NAME = "008_65du7000_16_130_tr1_680cc.sdy"
SAMPLE_DIR = '/home/data/samsung/data_for_learning/cover_rear'
MODEL_NAME = "2601_filltime_cover_rear_distfeatures"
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
model = ij.Model.cover_rear.filltime.from_name(MODEL_NAME,model_select='bytearray_for_train_10000')

params = ij.load_prams(MODEL_NAME)
# params = model.model.init(
#     rngs=jax.random.PRNGKey(0),
#     node_position=batch.node_position,
#     properties=batch.properties,
#     gates=batch.gates,
#     density=batch.density,
#     init_dist=batch.init_dist,
# )

#%%
path_ls = sorted(glob.glob('/home/data/samsung/data_for_learning/cover_rear/*.sdy'))
train_paths = path_ls[:10]
test_paths = path_ls[10:11]


#%%
train_ds = list()
for p in tqdm(train_paths):
    try:
        train_ds.append(ij.Data.cover_rear.filltime.for_train(sample_path=p).to_batch(batched_node_size=10_000,with_features=True))
    except Exception as e:
        print(f"Error for {p}\n",e)
        pass

#%%
test_ds = list()
for p in tqdm(test_paths):
    try:
        test_ds.append(ij.Data.cover_rear.filltime.for_train(sample_path=p).to_batch(batched_node_size=10_000,with_features=True))
    except Exception as e:
        print(f"Error for {p}\n",e)
        pass

#%%
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(),
    params_dir='/home/code/samsung_export_release_split_2026/samsung_release/test_scripts/test_results/',
    params_name="trian_test_cr_filltime"
)

new_params = trainer.fit(
    train_ds, test_ds, params, 
    opt_state=trainer.optimizer.init(params),
    epochs=1
)
#%%
