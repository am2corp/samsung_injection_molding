# %% ----------------------------------------
# NAME = "03_filltime_cover_rear_distfeatures" # v1
NAME = "2601_filltime_cover_rear_distfeatures" # v2
# %% ----------------------------------------
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
# %% ----------------------------------------
import pickle
import jax
# %% ----------------------------------------
parent_dir = "/".join(__file__.split("/")[:-2])
sys.path.append(f"{parent_dir}/samsung_release")

import injection_simulation as ij
ijt = ij.types
param_path = f"{ij.PARAMS_DIR}/{NAME}.pkl"
# param_path = f"{ij.PARAMS_DIR}/03_filltime_cover_rear_distfeatures.pkl"
model_path = f"{ij.MODEL_DIR}/{NAME}.pkl"
# %% ----------------------------------------
from model_pkg import Exporter
from model_pkg.filltime_model import MoMoEGNOTwDist2Gate, ArgMoMoEGating
# %% ----------------------------------------
model = MoMoEGNOTwDist2Gate(
    num_blocks=8,
    features=128,
    num_heads=8,
    num_cross=1,
    out_dims=1,
    cf_max_freq=2**8,
    gating_arg=ArgMoMoEGating(
        features=64,
        max_freq=2**8,
        depth_expert=4,
        depth_moe=4,
        num_expert=16,
        num_moe=8,
        top_k_expert=8,
        top_k_moe=4,
        num_cross_expert=1,
        num_cross_moe=1
    )
)
# %% ----------------------------------------
with open(param_path,'rb') as f:
    params = pickle.load(f)
# %% ----------------------------------------
@jax.jit
def apply_fn(params, node_position, properties, gates, density, init_dist):
    return model.apply(
        params, node_position, properties, gates, density, init_dist
    )

@jax.jit
def init_fn(rngs, node_position, properties, gates, density, init_dist):
    return model.init(
        rngs, node_position, properties, gates, density, init_dist
    )
# %% ----------------------------------------
export = Exporter(
    apply_fn=apply_fn, 
    params=params.unfreeze() if not isinstance(params, dict) else params,
    init_fn=init_fn
)
# %% ----------------------------------------
model_export = export.apply_with_shape(
    node_position = "b,n,3",
    properties = "b,1,9",
    gates = "b,m,10",
    density = "b,8000,4",
    init_dist = "b,n,1"
).serialize(vjp_order=0)
# %% ----------------------------------------
model_export_2000 = export.apply_with_shape(
    node_position = "1,2000,3",
    properties = "1,1,9",
    gates = "1,m,10",
    density = "1,8000,4",
    init_dist = "b,2000,1"
).serialize(vjp_order=1)
# %% ----------------------------------------
model_export_10000 = export.apply_with_shape(
    node_position = "1,10000,3",
    properties = "1,1,9",
    gates = "1,m,10",
    density = "1,8000,4",
    init_dist = "b,10000,1"
).serialize(vjp_order=1)
# %% ----------------------------------------
model_init_export = export.init_with_shape(
    node_position = "b,n,3",
    properties = "b,1,9",
    gates = "b,m,10",
    density = "b,8000,4",
    init_dist = "b,n,1"
).serialize(vjp_order=0)
# %% ----------------------------------------
model_dict = dict(
    bytearray = model_export,
    to_fn = ij.train_utils.to_fn,
    bytearray_for_train_2000 = model_export_2000,
    bytearray_for_train_10000 = model_export_10000,
    init = model_init_export
)
# %% ----------------------------------------
with open(model_path, "wb") as fwb:
    pickle.dump(model_dict, fwb)
# %% ----------------------------------------
