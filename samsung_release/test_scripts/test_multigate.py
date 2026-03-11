# %% ----------------------------------------
MODEL_NAME = "PhoneFillTime_25.12"

# %% ----------------------------------------
import os, sys

sys.path.append('/home/code/samsung_export_release_split_2026/samsung_release')

import injection_simulation as ij
import pandas as pd
import jax
jax.config.update("jax_debug_infs", True)

import glob 

from tqdm import tqdm

#%%
from injection_simulation.src.pkg_module_tuple.utils.Visualizer import VizualizerBase as VB

from injection_simulation.src.pkg_module_tuple.RawData.PhoneFillTime.RawDataForPhoneFillTime_df import RawDataForPhoneFillTime
from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime.FeatRunnerDirection import FeatRunnerDirection
from injection_simulation.src.pkg_module_tuple.DataSet.PhoneFillTime.DataSetPhoneFilltimeFull import DataSetPhoneFillTimeFull

# %% ----------------------------------------

sample_path = '/home/code/samsung_export_release_split_2026/samsung_release/data/NewData/0211_MX_AICAE_Deco.mpi/cae_front_deco_main_c1_022t_3d.sdy'

ds1 = ij.Data.phone.filltime.for_train(sample_path=sample_path).subsample_product_nodes()
ds2 = ij.Data.phone.filltime.for_train_with_gates(sample_path=sample_path).subsample_product_nodes()
ds3 = ij.Data.phone.filltime.for_inference(sample_path=sample_path).subsample_product_nodes()
ds4 = ij.Data.phone.filltime.for_inference_with_gates(sample_path=sample_path).subsample_product_nodes()

vb = VB()
vb.plot_values(position=ds4.runner_coordinates,value=ds4.runner_distance)

#%%
data_dir = glob.glob('/home/code/samsung_export_release_split_2026/samsung_release/data/NewData/0211_MX_AICAE_Deco.mpi/*.sdy')
all_data = [ij.Data.phone.filltime.for_train_with_gates(sample_path=p).subsample_product_nodes() for p in tqdm(data_dir)]

#%%
model = ij.Model.phone.filltime.from_name(MODEL_NAME)
params = ij.load_prams(MODEL_NAME)


#%%
id = 0
vb.plot_values(position=all_data[id].runner_coordinates,
            value=all_data[id].runner_distance).show()

vb.plot_values(position=all_data[id].product_coordinates,
            value=all_data[id].product_distance).show()

#%%
predict_1 = model.predict(params,all_data[0])

#%%

predict_1 = model.predict(params,all_data[0])
#%%
predicts = jax.tree_map(lambda x:model.predict(params,x),
                        all_data,
                        is_leaf=lambda x: isinstance(x,DataSetPhoneFillTimeFull))

#%%
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(lr=1e-6),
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
