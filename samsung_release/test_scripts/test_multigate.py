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
all_data = [ij.Data.phone.filltime.for_train_with_gates(sample_path=p).subsample_product_nodes() for p in tqdm(data_dir[2:4])]

#%%
data_dir[2:4]

#%%
# model = ij.Model.phone.filltime.from_name(MODEL_NAME)
model = FullModel(
    k_neighbors=20,
    n_att_block=2,
    encoder_dim=64,
    process_dim=128,
)

params = ij.load_prams(MODEL_NAME)

def predict_fn(params,batch:DataSetPhoneFillTimeFull):

    runner_predict, prod_predict = model.apply(params,
                                        runner_dist=batch.runner_distance,
                                        runner_features=batch.runner_features,
                                        runner_edge_features=batch.runner_edge_features,
                                        runner_senders=batch.runner_senders,
                                        runner_receivers=batch.runner_receivers,
                                        properties=batch.properties,
                                        linker_run_prod_idx=batch.linker_run_prod_idx,
                                        product_linker_features=batch.product_linker_features,
                                        product_coordinates=batch.product_coordinates,
                                        product_distance=batch.product_distance,
                                        product_senders=batch.product_senders,
                                        product_receivers=batch.product_receivers,
                                        n2g_receivers=batch.grid_id_receivers,
                                        n2g_senders=batch.product_id_senders,
                                        grid_density=batch.grid_density,
                                        grid_coordinates=batch.grid_coordinates
                                        )
                    
    return runner_predict * 1e-1, prod_predict * 1e-1

#%%
batch = all_data[0]
# vb.plot_values(position=batch.runner_coordinates,
#             value=batch.runner_distance).show()

# vb.plot_values(position=batch.product_coordinates,
#             value=batch.product_distance).show()

#%%
predict_fn(params,batch)

#%%
x = jnp.ones((len(batch.product_id_senders),64))

grid_features = jax.ops.segment_max(
    data=x[batch.product_id_senders],
    segment_ids=batch.grid_id_receivers,
    num_segments=1800
)

# jnp.nan_to_num(grid_features,neginf=0)

#%%
predict_fn(params,batch)


#%%
predicts = jax.tree_util.tree_map(lambda x: predict_fn(params,x),
                        all_data,
                        is_leaf=lambda x: isinstance(x,DataSetPhoneFillTimeFull))

#%%
predict_1 = model.predict(params,all_data[0])

predict_2 = model.predict(params,all_data[3])

#%%
jax.tree_util.tree_map(lambda x: jnp.isinf(x).any(),tree=predict_1)

#%%
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(lr=1e-3),
    params_dir='/home/code/samsung_export_release_split_2026/samsung_release/test_scripts/test_results/',
    params_name="train_test_phone_filltime"
)

trainer.fit(
    train_ds=all_data[3:4],
    test_ds=all_data[3:4],
    params=params,
    opt_state=trainer.optimizer.init(params),
    epochs=1
)
# %%
