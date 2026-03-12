# %% ----------------------------------------
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

parent_dir = "/".join(__file__.split("/")[:-2])
sys.path.append(f"{parent_dir}/samsung_release")

# %% ----------------------------------------
import typing as tp

import pickle
import jax

#%%
import injection_simulation as ij
from model_pkg import ij_types
Array = ij_types.Array
Shape = ij_types.Shape
#%%
from model_pkg.PhoneFillTime import FullModel

#%%
from injection_simulation.src.pkg_module_tuple.DataSet import DataSetPhoneFillTimeFull

from model_pkg.exporter import Exporter
from model_pkg.exporter_to_fn import to_fn

#%%
PARAMS_DIR = '/home/code/samsung_SuperFastAccurateInjectionSimulation/model_export/exported/params'
MODEL_DIR = '/home/code/samsung_SuperFastAccurateInjectionSimulation/model_export/exported/models'

NAME = "PhoneFillTime_25.12"

# %% ----------------------------------------
param_path = f"{PARAMS_DIR}/{NAME}.pkl"
model_path = f"{MODEL_DIR}/{NAME}.pkl"

# %% ----------------------------------------
with open(param_path,'rb') as f:
    params:tp.Dict = pickle.load(f)

#%%
model = FullModel(
    k_neighbors=20,
    n_att_block=2,
    encoder_dim=64,
    process_dim=128,
)

# %% ----------------------------------------
@jax.jit
def apply_fn(params,
            runner_dist,
            runner_features,
            runner_edge_features,
            runner_senders,
            runner_receivers,
            properties,
            linker_run_prod_idx,
            product_linker_features,
            product_coordinates,
            product_distance,
            product_senders,
            product_receivers,
            n2g_receivers,
            n2g_senders,
            grid_density,
            grid_coordinates
            ) -> Array[float,Shape['ts , 1']]:

    runner_predict, prod_predict = model.apply(params,
                                        runner_dist=runner_dist,
                                        runner_features=runner_features,
                                        runner_edge_features=runner_edge_features,
                                        runner_senders=runner_senders,
                                        runner_receivers=runner_receivers,
                                        properties=properties,
                                        linker_run_prod_idx=linker_run_prod_idx,
                                        product_linker_features=product_linker_features,
                                        product_coordinates=product_coordinates,
                                        product_distance=product_distance,
                                        product_senders=product_senders,
                                        product_receivers=product_receivers,
                                        n2g_receivers=n2g_receivers,
                                        n2g_senders=n2g_senders,
                                        grid_density=grid_density,
                                        grid_coordinates=grid_coordinates
                                        )
                    
    return runner_predict * 1e-1, prod_predict * 1e-1

@jax.jit
def init_fn(rngs,
            runner_dist,
            runner_features,
            runner_edge_features,
            runner_senders,
            runner_receivers,
            properties,
            linker_run_prod_idx,
            product_linker_features,
            product_coordinates,
            product_distance,
            product_senders,
            product_receivers,
            n2g_receivers,
            n2g_senders,
            grid_density,
            grid_coordinates) -> Array[float,Shape['ts , 1']]:

    return model.init(rngs,
                    runner_dist=runner_dist,
                    runner_features=runner_features,
                    runner_edge_features=runner_edge_features,
                    runner_senders=runner_senders,
                    runner_receivers=runner_receivers,
                    properties=properties,
                    linker_run_prod_idx=linker_run_prod_idx,
                    product_linker_features=product_linker_features,
                    product_coordinates=product_coordinates,
                    product_distance=product_distance,
                    product_senders=product_senders,
                    product_receivers=product_receivers,
                    n2g_receivers=n2g_receivers,
                    n2g_senders=n2g_senders,
                    grid_density=grid_density,
                    grid_coordinates=grid_coordinates
                    )
    
# %% ----------------------------------------
export = Exporter(
    apply_fn=apply_fn, 
    params=params.unfreeze() if not isinstance(params, dict) else params,
    init_fn=init_fn
)

#%%
ds = DataSetPhoneFillTimeFull.from_sample_dir(sample_dir='/home/data/samsung/data_for_learning/cell_phone/new_rear_original_resin_300_pack_60.sdy')
batch = ds.subsample_product_nodes(n_prodcut_nodes=50000,k_nn_edges=20)

# %% ----------------------------------------
model_export = export.apply_with_shape(
    runner_dist="r",
    runner_senders="int,r_edge",
    runner_receivers="int,r_edge",
    runner_features="r,3",
    runner_edge_features="r_edge,5",
    product_coordinates="50000,3",
    product_distance="50000",
    product_senders="int,1000000,",
    product_receivers="int,1000000",
    product_linker_features="50000,2",
    grid_coordinates="1800,3",
    grid_density="1800",
    n2g_senders="int,50000",
    n2g_receivers="int,50000",
    properties="1,9",
    linker_run_prod_idx="int,l,2",
).serialize(vjp_order=1)

# %% ----------------------------------------
model_init_export = export.init_with_shape(
    runner_dist="r",
    runner_senders="int,r_edge",
    runner_receivers="int,r_edge",
    runner_features="r,3",
    runner_edge_features="r_edge,5",
    product_coordinates="50000,3",
    product_distance="50000",
    product_senders="int,1000000,",
    product_receivers="int,1000000",
    product_linker_features="50000,2",
    grid_coordinates="1800,3",
    grid_density="1800",
    n2g_senders="int,50000",
    n2g_receivers="int,50000",
    properties="1,9",
    linker_run_prod_idx="int,l,2",
).serialize(vjp_order=0)
# %% ----------------------------------------
model_dict = dict(
    bytearray = model_export,
    to_fn = to_fn,
    init = model_init_export
)
# %% ----------------------------------------
with open(model_path, "wb") as fwb:
    pickle.dump(model_dict, fwb)
# %% ----------------------------------------
