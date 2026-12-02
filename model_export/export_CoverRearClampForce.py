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
from model_pkg.CoverRearClampForce import NodeGateMLPBound

#%%
from injection_simulation.src.pkg_module_tuple.DataSet import DataSetPhoneDeflection

from model_pkg.exporter import Exporter
from model_pkg.exporter_to_fn import to_fn


#%%
RELEASE_DIR = Path(__file__).parent.parent / 'samsung_release'
MODEL_DIR = RELEASE_DIR / 'test_scripts/models'
PARAMS_DIR = RELEASE_DIR / 'injection_simulation/params'


# %% ----------------------------------------
NAME = "CoverRearClampForce_26.12_test"
param_path = f"{PARAMS_DIR}/{NAME}.pkl"
model_path = f"{MODEL_DIR}/{NAME}.pkl"

# %% ----------------------------------------
with open(param_path,'rb') as f:
    params:tp.Dict = pickle.load(f)

#%%
model = NodeGateMLPBound(
    dim=256
)

# %% ----------------------------------------
@jax.jit
def apply_fn(params,
            node_thickness,
            node_gate_id,
            gate_coord,
            gate_init_state,
            gate_area,
            gate_times,
            gate_last2bound,
            gate_init_id,
            properties) -> Array[float,Shape['ts , 1']]:

    predict = model.apply(params,
                        node_thickness=node_thickness,
                        node_gate_id=node_gate_id,
                        gate_coord=gate_coord,
                        gate_init_state=gate_init_state,
                        gate_area=gate_area,
                        gate_times=gate_times,
                        gate_last2bound = gate_last2bound,
                        gate_init_id=gate_init_id,
                        properties=properties
                        )
    
    return predict * 1e3

@jax.jit
def init_fn(rngs,
            node_thickness,
            node_gate_id,
            gate_coord,
            gate_init_state,
            gate_area,
            gate_times,
            gate_last2bound,
            gate_init_id,
            properties) -> Array[float,Shape['ts , 1']]:

    return model.init(rngs,
                    node_thickness=node_thickness,
                    node_gate_id=node_gate_id,
                    gate_coord=gate_coord,
                    gate_init_state=gate_init_state,
                    gate_area=gate_area,
                    gate_times=gate_times,
                    gate_last2bound = gate_last2bound,
                    gate_init_id=gate_init_id,
                    properties=properties
                    )
    
# %% ----------------------------------------
export = Exporter(
    apply_fn=apply_fn, 
    params=params.unfreeze() if not isinstance(params, dict) else params,
    init_fn=init_fn
)
# %% ----------------------------------------
model_export = export.apply_with_shape(
    node_thickness = "n,1",
    node_gate_id=("n",jnp.int32),
    gate_coord="g,2",
    gate_init_state="g,1",
    gate_area="g,1",
    gate_times="100,g,2",
    gate_last2bound="g,3",
    gate_init_id=("g_init",jnp.int32),
    properties="1,10",
).serialize(vjp_order=1)
# %% ----------------------------------------
model_init_export = export.init_with_shape(
    node_thickness = "n,1",
    node_gate_id=("n",jnp.int32),
    gate_coord="g,2",
    gate_init_state="g,1",
    gate_area="g,1",
    gate_times="100,g,2",
    gate_last2bound="g,3",
    gate_init_id=("g_init",jnp.int32),
    properties="1, 10",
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
