# %% ----------------------------------------
NAME = "1122_cover_rear_augment"
# %% ----------------------------------------
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
# %% ----------------------------------------
import pickle
import jax
# %% ----------------------------------------
parent_dir = "/".join(__file__.split("/")[:-2])
sys.path.append(f"{parent_dir}/samsung_release")

import injection_simulation as ij

param_path = f"{ij.PARAMS_DIR}/{NAME}.pkl"
model_path = f"{ij.MODEL_DIR}/{NAME}.pkl"
# %% ----------------------------------------
from model_pkg import Exporter
from model_pkg.temperature_model_contextual import ContextualTransformer
# %% ----------------------------------------
model = ContextualTransformer(
    position_size=3,
    position_head_size=16,
    position_random_size=16,
    value_size=1,
    value_head_size=16,
    out_size=1,
    num_heads=4,
    num_blocks=2,
    expansion=1,
    redraw=True
)
# %% ----------------------------------------
with open(param_path,'rb') as f:
    params = pickle.load(f)
# %% ----------------------------------------
@jax.jit
def apply_fn(
    params, node_position, node_value, 
    valve_position, valve_value, valve_mask, 
    delta_t, flow_rate
):
    return model.apply(
        params, node_position, node_value, 
        valve_position, valve_value, valve_mask, 
        delta_t, flow_rate
    )

@jax.jit
def init_fn(
    rngs, node_position, node_value, 
    valve_position, valve_value, valve_mask, 
    delta_t, flow_rate
):
    return model.init(
        rngs, node_position, node_value, 
        valve_position, valve_value, valve_mask, 
        delta_t, flow_rate
    )
# %% ----------------------------------------
export = Exporter(
    apply_fn=apply_fn,
    params=params.unfreeze() if not isinstance(params, dict) else params,
    init_fn=init_fn
)
# %% ----------------------------------------
model_export = export.apply_with_shape(
    node_position = "b,e,3",
    node_value = "b,e,1", 
    valve_position = "b,g,3", 
    valve_value = "b,g,1", 
    valve_mask = ("b,g,1", jax.numpy.int32),
    delta_t = "",
    flow_rate = "",
).serialize(vjp_order=1)
# %% ----------------------------------------
model_init_export = export.init_with_shape(
    node_position = "b,e,3",
    node_value = "b,e,1", 
    valve_position = "b,g,3", 
    valve_value = "b,g,1", 
    valve_mask = ("b,g,1", jax.numpy.int32),
    delta_t = "",
    flow_rate = "",
).serialize(vjp_order=0)
# %% ----------------------------------------
model_dict = dict(
    bytearray = model_export,
    to_fn = ij.train_utils.to_fn,
    init = model_init_export
)
# %% ----------------------------------------
with open(model_path, "wb") as fwb:
    pickle.dump(model_dict, fwb)
# %% ----------------------------------------
