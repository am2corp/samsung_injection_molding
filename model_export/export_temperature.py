# %% ----------------------------------------
NAME = "modulate_no_loss_scale"
# NAME = '1101_pe_bias_mask_processor'
# %% ----------------------------------------
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
# %% ----------------------------------------
import pickle
import numpy as np
import jax
from jax import export
# %% ----------------------------------------
parent_dir = "/".join(__file__.split("/")[:-2])
sys.path.append(f"{parent_dir}/samsung_release")

import injection_simulation as ij

param_path = f"{ij.PARAMS_DIR}/{NAME}.pkl"
model_path = f"{ij.MODEL_DIR}/{NAME}.pkl"
# %% ----------------------------------------
from model_pkg.temperature_model import Transformer
# %% ----------------------------------------
model = Transformer(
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
dyn_scope = export.SymbolicScope()

node_position_shape = jax.ShapeDtypeStruct(export.symbolic_shape(
    "b,e,3", scope=dyn_scope), np.float32)
node_value_shape = jax.ShapeDtypeStruct(export.symbolic_shape(
    "b,e,1", scope=dyn_scope), np.float32)
valve_position_shape = jax.ShapeDtypeStruct(export.symbolic_shape(
    "b,g,3", scope=dyn_scope), np.float32)
valve_value_shape = jax.ShapeDtypeStruct(export.symbolic_shape(
    "b,g,1", scope=dyn_scope), np.float32)
valve_mask_shape = jax.ShapeDtypeStruct(export.symbolic_shape(
    "b,g,1", scope=dyn_scope), np.int32)
delta_t_shape = jax.ShapeDtypeStruct((),dtype=np.float32)

@jax.jit
def apply_fn(params, node_position, node_value, valve_position, valve_value, valve_mask, delta_t):
    return model.apply(params, node_position, node_value, valve_position, valve_value, valve_mask, delta_t)

model_export = export.export(apply_fn)(
    params=params.unfreeze(), 
    node_position=node_position_shape, 
    node_value=node_value_shape, 
    valve_position=valve_position_shape, 
    valve_value=valve_value_shape, 
    valve_mask=valve_mask_shape, 
    delta_t=delta_t_shape
)

serialized: bytearray = model_export.serialize(vjp_order=1)
# %% ----------------------------------------
model_dict = dict(
    bytearray = serialized,
    to_fn = ij.train_utils.to_fn
)
# %% ----------------------------------------
with open(model_path, "wb") as fwb:
    pickle.dump(model_dict, fwb)
# %% ----------------------------------------
