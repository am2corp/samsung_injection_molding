# %% ----------------------------------------
import os, sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '3'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

ROOT_DIR = Path(__file__).parent.parent 
RELEASE_DIR = ROOT_DIR / 'samsung_release'
sys.path.append(f"{ROOT_DIR}/samsung_release")

# %% ----------------------------------------
import typing as tp

import pickle
import jax
import jax.numpy as jnp

#%%
import injection_simulation as ij
from model_pkg import ij_types
Array = ij_types.Array
Shape = ij_types.Shape

#%%
from model_pkg.PhoneDeflection import Model

#%%
from injection_simulation.src.pkg_module_tuple.DataSet import DataSetPhoneDeflection

from model_pkg.exporter import Exporter
from model_pkg.exporter_to_fn import to_fn


#%%
RELEASE_DIR = Path(__file__).parent.parent / 'samsung_release'


#%%
MODEL_DIR = RELEASE_DIR / 'test_scripts/models'
PARAMS_DIR = RELEASE_DIR / 'injection_simulation/params'

NAME = "PhoneDeflection_26.12_test"
# %% ----------------------------------------
param_path = f"{PARAMS_DIR}/{NAME}.pkl"
model_path = f"{MODEL_DIR}/{NAME}.pkl"

# %% ----------------------------------------
with open(param_path,'rb') as f:
    params:tp.Dict = pickle.load(f)

#%%
model = Model(
    k_neighbors=20,
    n_att_block=2,
    dim_encoder=64,
    dim_hidden=128,
)

# %% ----------------------------------------
@jax.jit
def apply_fn(params,
            coordinates,
            distance,
            senders,
            receivers,
            n2g_receivers,
            n2g_senders,
            grid_density,
            grid_coordinates,
            properties,
                ) -> Array[float,Shape['n_nodes , 1']]:

    predict = model.apply(params,
                        coordinates=coordinates,
                        distance=distance,
                        senders=senders,
                        receivers=receivers,
                        n2g_receivers=n2g_receivers,
                        n2g_senders=n2g_senders,
                        grid_density=grid_density,
                        grid_coordinates=grid_coordinates,
                        properties=properties,)
                    
    return predict

@jax.jit
def init_fn(rngs,
            coordinates,
            distance,
            senders,
            receivers,
            n2g_receivers,
            n2g_senders,
            grid_density,
            grid_coordinates,
            properties,) -> Array[float,Shape['ts , 1']]:

    return model.init(rngs,
                    coordinates=coordinates,
                        distance=distance,
                        senders=senders,
                        receivers=receivers,
                        n2g_receivers=n2g_receivers,
                        n2g_senders=n2g_senders,
                        grid_density=grid_density,
                        grid_coordinates=grid_coordinates,
                        properties=properties,
                    )
    
# %% ----------------------------------------
export = Exporter(
    apply_fn=apply_fn, 
    params=params.unfreeze() if not isinstance(params, dict) else params,
    init_fn=init_fn
)

#%%
ds = DataSetPhoneDeflection.from_sample_dir(sample_dir='/home/data/samsung/data_for_learning/cell_phone/new_rear_original_resin_300_pack_60.sdy')
batch = ds.subsample_product_nodes(n_prodcut_nodes=50000,k_nn_edges=20)

# %% ----------------------------------------
model_export = export.apply_with_shape(
    coordinates="50000,3",
    distance="50000",
    senders=("1000000", jnp.int32),
    receivers=("1000000", jnp.int32),
    n2g_receivers=("50000", jnp.int32),
    n2g_senders=("50000", jnp.int32),
    grid_density="1800",
    grid_coordinates="1800,3",
    properties="1,10",
).serialize(vjp_order=1)

# %% ----------------------------------------
model_init_export = export.init_with_shape(
    coordinates="50000,3",
    distance="50000",
    senders=("1000000", jnp.int32),
    receivers=("1000000", jnp.int32),
    n2g_receivers=("50000", jnp.int32),
    n2g_senders=("50000", jnp.int32),
    grid_density="1800",
    grid_coordinates="1800,3",
    properties="1,10",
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
