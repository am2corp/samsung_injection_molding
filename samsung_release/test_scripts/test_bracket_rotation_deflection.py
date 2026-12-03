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

from injection_simulation.src.pkg_module_tuple.DataSet.PhoneDeflection.DataSetPhoneDeflection import DataSetPhoneDeflection

from injection_simulation.src.pkg_module_tuple.utils.Visualizer import VizualizerBase as VB

MODEL_NAME = "PhoneDeflection_25.12"
PARAMS_PATH = "//home/code/samsung_export_release_split_2026/samsung_release/test_scripts/test_results/cambrcket_filltime_test_last.pkl"
vb = VB()

#%%
comparing_sample = "/home/code/samsung_export_release_split_2026/samsung_release/data/rotation_issue/automesh_on3_case001_jk.sdy"
batch_comp = ij.Data.phone.deflection.for_inference(comparing_sample)

#%%
DATA_DIR = Path(__file__).parent.parent / 'data/rotation_issue_1125'

SAMPLE_NAME_LIST = [
    'original', # Original
    '90',
    '180',
    '270',
]

#%%
datadict:Dict[str,DataSetPhoneDeflection] = dict()

for name in tqdm(SAMPLE_NAME_LIST):
    data_dir = (Path(DATA_DIR) / name).absolute()
    data  = ij.Data.phone.deflection.for_train(sample_path=data_dir)
    datadict[name] = data

#%%
original = datadict[SAMPLE_NAME_LIST[0]]

vb.plot_values(
    position=original.node_coordinates,
    value=original.node_distance
)

#%%
model = ij.Model.phone.deflection.from_name(MODEL_NAME)
with open(PARAMS_PATH,'rb') as f:
    params = pickle.load(f)


#%%
train_batch = original.subsample_product_nodes()
params_init = model.model.init(
    rngs=jax.random.PRNGKey(0),
    grid_density=train_batch.grid_density,
    grid_coordinates=train_batch.grid_coordinates,
    distance=train_batch.node_distance,
    senders=train_batch.senders,
    receivers=train_batch.receivers,
    n2g_receivers=train_batch.grid_id_receivers,
    n2g_senders=train_batch.product_id_senders,
    coordinates=train_batch.node_coordinates,
    properties=train_batch.properties
)


#%%
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(5*1e-4),
    # params_dir=ij.PARAMS_DIR,
    params_dir='/home/code/samsung_export_release_split_2026/samsung_release/test_scripts/test_results',
    params_name="cambrcket_deflection_test"
)

train_ds = [train_batch]
test_ds = train_ds

params = trainer.fit(
    train_ds, test_ds, params_init, 
    opt_state=trainer.optimizer.init(params_init),
    epochs=250
)

#%%
prod_pred = model.predict(params,train_batch)

cmin = np.ones(shape=(3,)) * -5 * 1e-5
cmax = np.ones(shape=(3,)) * 5 * 1e-5

vb.plot_deflfection(
            position=train_batch.node_coordinates,
            deflection=prod_pred,
            cmin=cmin,
            cmax=cmax)

#%%
vb.plot_deflfection(
            position=train_batch.node_coordinates,
            deflection=train_batch.node_deflection,
            cmin=cmin,
            cmax=cmax)
            

#%%
batches = [datadict[n].subsample_product_nodes() for n in SAMPLE_NAME_LIST]

for b in batches:
    prod_pred = model.predict(params,b)
    vb.plot_deflfection(
        position=b.node_coordinates,
        deflection=prod_pred,
        cmin=cmin,
        cmax=cmax
    ).show()

#%%
# Actually only 2 of them are really rotated.
batch = batches[2]

#%%
vb.plot_values(
    position=batch.node_coordinates,
    value=batch.node_distance)