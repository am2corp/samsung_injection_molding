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
jax.config.update("jax_debug_infs", False)

import glob 

from tqdm import tqdm

from injection_simulation.src.pkg_module_tuple.utils.Visualizer import VizualizerBase as VB

from injection_simulation.src.pkg_module_tuple.RawData.PhoneFillTime.RawDataForPhoneFillTime_df import RawDataForPhoneFillTime
from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime.FeatRunnerDirection import FeatRunnerDirection
from injection_simulation.src.pkg_module_tuple.DataSet.PhoneFillTime.DataSetPhoneFilltimeFull import DataSetPhoneFillTimeFull

from model_pkg.PhoneFillTime import FullModel
from model_pkg.PhoneFillTime.Encoder import Encoder

vb = VB()
# %% ----------------------------------------

# sample_path = '/home/code/samsung_export_release_split_2026/samsung_release/data/NewData/0211_MX_AICAE_Deco.mpi/cae_front_deco_main_c1_022t_3d.sdy'

# ds1 = ij.Data.phone.filltime.for_train(sample_path=sample_path).subsample_product_nodes()
# ds2 = ij.Data.phone.filltime.for_train_with_gates(sample_path=sample_path).subsample_product_nodes()
# ds3 = ij.Data.phone.filltime.for_inference(sample_path=sample_path).subsample_product_nodes()
# ds4 = ij.Data.phone.filltime.for_inference_with_gates(sample_path=sample_path).subsample_product_nodes()

# vb.plot_values(position=ds4.runner_coordinates,value=ds4.runner_distance)

#%%
data_dir = sorted(glob.glob('/home/code/samsung_export_release_split_2026/samsung_release/data/NewData/0211_MX_AICAE_Deco.mpi/*.sdy'))
all_data = [ij.Data.phone.filltime.for_train_with_gates(sample_path=p).subsample_product_nodes() for p in tqdm(data_dir)]

#%%
for i,d in enumerate(all_data):
    d:DataSetPhoneFillTimeFull

    if d.properties[0,0]>10:
        print(f"{i}, High prop triggered")
        prop = d.properties
        prop[0,0] = 2.
        d._replace(properties=prop)

#%%
model = ij.Model.phone.filltime.from_name(MODEL_NAME)
# params = ij.load_prams(MODEL_NAME)
batch = all_data[0]
params = model.model.init(
    rngs=jax.random.PRNGKey(0),
    runner_dist=batch.runner_distance,
    runner_features=batch.runner_features,
    runner_edge_features=batch.runner_edge_features,
    runner_receivers=batch.runner_receivers,
    runner_senders=batch.runner_senders,
    linker_run_prod_idx=batch.linker_run_prod_idx,
    properties=batch.properties,
    product_linker_features=batch.product_linker_features,
    product_coordinates=batch.product_coordinates,
    product_distance=batch.product_distance,
    product_senders=batch.product_senders,
    product_receivers=batch.product_receivers,
    n2g_receivers=batch.grid_id_receivers,
    n2g_senders=batch.product_id_senders,
    grid_coordinates=batch.grid_coordinates,
    grid_density=batch.grid_density,
)

#%%
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(),
    params_dir='/home/code/samsung_export_release_split_2026/samsung_release/test_scripts/test_results/',
    params_name="train_test_phone_filltime"
)

trainer.fit(
    train_ds=all_data,
    test_ds=all_data,
    params=params,
    opt_state=trainer.optimizer.init(params),
    epochs=1
)
# %%
