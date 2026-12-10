#%%
import os, sys
from pathlib import Path

os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['CUDA_VISIBLE_DEVICES']='3'

sys.path.append(str(Path(__file__).parent.parent)) # samsung_release dir.
sys.path.append(str(Path(__file__).parent.parent.parent)) # root dir.

import injection_simulation as ij
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp

import glob 
import pickle
from pathlib import Path
from tqdm import tqdm
from typing import Dict

from injection_simulation.src.pkg_module_tuple.utils.Visualizer import VizualizerBase as VB

from injection_simulation.src.pkg_module_tuple.RawData.PhoneFillTime.RawDataForPhoneFillTime_df import RawDataForPhoneFillTime
from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime.FeatRunnerDirection import FeatRunnerDirection
from injection_simulation.src.pkg_module_tuple.DataSet.PhoneFillTime.DataSetPhoneFilltimeFull import DataSetPhoneFillTimeFull

MODEL_NAME = "PhoneFillTime_25.12"
PARAMS_PATH = "//home/code/samsung_export_release_split_2026/samsung_release/test_scripts/test_results/cambrcket_filltime_test_last.pkl"
vb = VB()

#%%
comparing_sample = "/home/code/samsung_export_release_split_2026/samsung_release/data/rotation_issue/automesh_on3_case001_jk.sdy"
batch_comp = ij.Data.phone.filltime.for_inference(comparing_sample)

#%%
DATA_DIR = Path(__file__).parent.parent / 'data/rotation_issue_1125'

SAMPLE_NAME_LIST = [
    'original', # Original
    '90',
    '180',
    '270',
]

#%%
datadict:Dict[str,DataSetPhoneFillTimeFull] = dict()

for name in tqdm(SAMPLE_NAME_LIST):
    data_dir = (Path(DATA_DIR) / name).absolute()
    data  = ij.Data.phone.filltime.for_train(sample_path=data_dir)
    datadict[name] = data

#%%
original = datadict[SAMPLE_NAME_LIST[0]]

vb.plot_values(
    position=original.product_coordinates,
    value=original.product_distance
)

#%%
model = ij.Model.phone.filltime.from_name(MODEL_NAME)

#%%
train_batch = original.subsample_product_nodes()

#%%
params_init = model.model.init(
    rngs=jax.random.PRNGKey(0),
    runner_dist=train_batch.runner_distance,
    runner_features=train_batch.runner_features,
    runner_edge_features=train_batch.runner_edge_features,
    runner_receivers=train_batch.runner_receivers,
    runner_senders=train_batch.runner_senders,
    linker_run_prod_idx=train_batch.linker_run_prod_idx,
    properties=train_batch.properties,
    product_linker_features=train_batch.product_linker_features,
    product_coordinates=train_batch.product_coordinates,
    product_distance=train_batch.product_distance,
    product_senders=train_batch.product_senders,
    product_receivers=train_batch.product_receivers,
    n2g_receivers=train_batch.grid_id_receivers,
    n2g_senders=train_batch.product_id_senders,
    grid_coordinates=train_batch.grid_coordinates,
    grid_density=train_batch.grid_density,
)

#%%
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(1e-4),
    params_dir='/home/code/samsung_export_release_split_2026/samsung_release/test_scripts/test_results',
    params_name="cambrcket_filltime_test"
)

train_ds = [train_batch]
test_ds = train_ds

params = trainer.fit(
    train_ds, test_ds, params_init, 
    opt_state=trainer.optimizer.init(params_init),
    epochs=200
)

#%%
run_pred, prod_pred = model.predict(params,train_batch)
vb.plot_values(position=train_batch.product_coordinates,
            value=prod_pred)

#%%
pred_df = model.predict_to_df(params,train_batch)

#%%
vb.plot_values(position=train_batch.product_coordinates,
            value=train_batch.product_filltime)

#%%
batches = [datadict[n].subsample_product_nodes() for n in SAMPLE_NAME_LIST]

for b in batches:
    run_pred, prod_pred = model.predict(params,b)
    vb.plot_values(
        position=b.product_coordinates,
        value=prod_pred
    ).show()

#%%
# Actually only 2 of them are really rotated.
batch = batches[2]

#%%
vb.plot_values(
    position=batch.runner_coordinates,
    value=batch.runner_distance
)