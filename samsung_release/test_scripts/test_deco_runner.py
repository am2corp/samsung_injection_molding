# %% ----------------------------------------
MODEL_NAME = "PhoneFillTime_25.12"

# %% ----------------------------------------
import os, sys

sys.path.append('/home/code/samsung_export_release_split_2026/model_export')
sys.path.append('/home/code/samsung_export_release_split_2026/samsung_release')

import injection_simulation as ij
import pandas as pd
import jax
import jax.numpy as jnp

from glob import glob
from tqdm import tqdm
from typing import List
from pathlib import Path
#%%

from injection_simulation.src.pkg_module_tuple.DataSet.PhoneFillTime.DataSetPhoneFilltimeFull import DataSetPhoneFillTimeFull
from injection_simulation.src.pkg_module_tuple.utils.Visualizer import VizualizerBase as VB

from injection_simulation.src.pkg_module_tuple.utils.Element1DExtract import Element1DCold

#%%

SAMPLE_DIR = '/home/code/samsung_export_release_split_2026/samsung_release/data/NewData/phone_rear_fill_time'
paths = sorted(glob(SAMPLE_DIR + '/*.sdy'))

#%%
def is_any_nan(data,reduce=True):

    from operator import add

    isnan_tree = jax.tree_util.tree_map(lambda x: jnp.isnan(x).any(),data)

    if reduce:
        isnan_tree = jax.tree_util.tree_reduce(add,tree=isnan_tree)

    else:
        isnan_tree, _ = jax.tree_util.tree_flatten(isnan_tree)

    return isnan_tree

# %%
ds:List[DataSetPhoneFillTimeFull] = list()

for i,p in tqdm(enumerate(paths),total=len(paths)):

    data = ij.Data.phone.filltime.for_train_with_gates(sample_path=p).subsample_product_nodes()


    if is_any_nan(data):
        print(f'Error {i}')
        print(p)
    
    else:
        ds.append(data)

#%%
#### TEST TRAINING

model = ij.Model.phone.filltime.from_name(MODEL_NAME)
params = ij.load_prams(MODEL_NAME)

# Prediction using dataframes
predict = model.predict(params,ds[0])

# 3.2 training process
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(lr=5*1e-4),
    params_dir='test_scripts/test_results',
    params_name="train_test_phone_filltime"
)

new_params = trainer.fit(
    ds, ds, params, 
    opt_state=trainer.optimizer.init(params),
    epochs=1
)

#%%
#### CHECKING ERROR
batch = ds[8].subsample_product_nodes()
is_any_nan(batch,reduce=False)
# Runner node features and edges are not correctyl pre-processed

#%%
error_idx = jnp.where(jnp.isnan(batch.runner_features).any(axis=1))[0]

#%%
batch.runner_raw_idx[error_idx]

#%%
vb = VB()
vb.plot_position(batch.runner_coordinates)

#%%
vb.plot_values(batch.runner_coordinates,value=batch.runner_distance)

#%%
sample_path = Path(paths[8])
element= Element1DCold()
element.load_1d_data_from_csv(path=sample_path / 'runnerElement.csv')
element.load_coordinates(path=sample_path / 'coordinates.csv')
element.load_tset_from_csv(path=sample_path / 'tcode_runner.csv')

element.merge_with_coordinates()
element.merge_with_tset()

#%%
