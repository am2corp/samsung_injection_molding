# %% ----------------------------------------
NAME = "tot_model_init"
# %% ----------------------------------------
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
# %% ----------------------------------------
import pickle
import jax
# %% ----------------------------------------
parent_dir = "/".join(__file__.split("/")[:-2])
print(parent_dir)
sys.path.append(f"{parent_dir}/samsung_release")
# %% ----------------------------------------
import injection_simulation as ij

param_path = f"{ij.PARAMS_DIR}/{NAME}.pkl"
model_path = f"{ij.MODEL_DIR}/{NAME}.pkl"
# %% ----------------------------------------
from model_pkg import Exporter
from model_pkg.tot_model import TotTransformer
# %% ----------------------------------------
model = TotTransformer(
    position_size=3,
    position_head_size=16,
    position_random_size=16,
    value_size=1,
    value_head_size=16,
    num_heads=4,
    num_blocks=2,
    expansion=1,
    redraw=True
)
# %% ----------------------------------------
SAMPLE_NAME = '(final)65q60a_cover_egm_(____).sdy'
SAMPLE_DIR = '/home/data/samsung/cover_rear_analysisLog'
TEMP_SCALE = 0.01
batch = ij.SampleData.for_train(
    sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}",
    num_of_time_step=50,
    node_subsample_size=30_000
).to_batch(temperature_scale=TEMP_SCALE)
# %% ----------------------------------------
batch.node_position.shape
# %% ----------------------------------------
# with open(param_path,'rb') as f:
#     params = pickle.load(f)
# %% ----------------------------------------
@jax.jit
def apply_fn(params, node_position, node_value, valve_position, valve_value, valve_mask, delta_t):
    return model.apply(params, node_position, node_value, valve_position, valve_value, valve_mask, delta_t)
# %% ----------------------------------------
export = Exporter(
    apply_fn=apply_fn,
    params=params.unfreeze()
)
# %% ----------------------------------------
model_export = export.apply_with_shape(
    node_position = "b,e,3",
    node_value = "b,e,1", 
    valve_position = "b,g,3", 
    valve_value = "b,g,1", 
    valve_mask = ("b,g,1", jax.numpy.int32),
    delta_t = ""
).serialize(vjp_order=1)
# %% ----------------------------------------
model_dict = dict(
    bytearray = model_export,
    to_fn = ij.train_utils.to_fn
)
# %% ----------------------------------------
with open(model_path, "wb") as fwb:
    pickle.dump(model_dict, fwb)
# %% ----------------------------------------
