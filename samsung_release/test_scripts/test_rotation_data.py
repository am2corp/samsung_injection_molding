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
# PARAMS_PATH = "/home/code/samsung_export_release_split_2026/samsung_release/data/rotation_issue/rotate1/_checkpoints/4f65ed1ef21e469a8e35fa89b460e551/filltime/cambracketR2C3_filltime_20261105_160054.pkl"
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
with open(PARAMS_PATH,'rb') as f:
    params = pickle.load(f)


#%%
train_batch = original.subsample_product_nodes()
run_pred, prod_pred = model.predict(params,train_batch)

#%%
# trainer = ij.train_utils.Trainer(
#     loss_fn=model.loss_fn,
#     optimizer=ij.train_utils.get_adam(5*1e-5),
#     # params_dir=ij.PARAMS_DIR,
#     params_dir='/home/code/samsung_export_release_split_2026/samsung_release/test_scripts/test_results',
#     params_name="cambrcket_filltime_test"
# )

# train_ds = [train_batch]
# test_ds = train_ds

# params = trainer.fit(
#     train_ds, test_ds, params, 
#     opt_state=trainer.optimizer.init(params),
#     epochs=100
# )

#%%
run_pred, prod_pred = model.predict(params,train_batch)
vb.plot_values(position=train_batch.product_coordinates,
            value=prod_pred)

#%%

batches = [datadict[n].subsample_product_nodes() for n in SAMPLE_NAME_LIST]

for b in batches:
    run_pred, prod_pred = model.predict(params,b)
    vb.plot_values(
        position=b.product_coordinates,
        value=b.product_distance
    ).show()

#%%
# Actually only 2 of them are really rotated.
batch = batches[2]

#%%
vb.plot_values(
    position=batch.runner_coordinates,
    value=batch.runner_distance
)