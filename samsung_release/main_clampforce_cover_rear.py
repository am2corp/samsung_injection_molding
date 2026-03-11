# %% ----------------------------------------
SAMPLE_NAME = "008_65du7000_16_130_tr1_680cc.sdy"
SAMPLE_DIR = '/home/data/samsung/data_for_learning/cover_rear'
MODEL_NAME = "CoverRearClampForce_25.12"
# %% ----------------------------------------
import injection_simulation as ij

import pandas as pd
# %% ----------------------------------------
# 1. Inference data processing
batch = ij.Data.cover_rear.clampforce.for_inference(
    sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}"
)

# 1.1 Loading data directly from dataframes
sample_path = f"{SAMPLE_DIR}/{SAMPLE_NAME}"
coordinates_csv = sample_path + "/coordinates.csv"
gates_csv = sample_path + "/gates.csv"
vgc_csv = sample_path + "/valve_gate_controllers.csv"
edges_csv = sample_path + "/edges.csv"
properties_csv = sample_path + "/property.csv"
runners_csv = sample_path + "/runners.csv"
pack_holding_csv = sample_path + "/pack_holding_control.csv"
clampforce_csv = sample_path + '/clampforce.csv'
filltime_csv = sample_path + "/filltime.csv"

coordinates = pd.read_csv(coordinates_csv)
gates = pd.read_csv(gates_csv)
vgc = pd.read_csv(vgc_csv)
properties = pd.read_csv(properties_csv)
edges = pd.read_csv(edges_csv)
pack_holding = pd.read_csv(pack_holding_csv) if pack_holding_csv is not None else None
runner = pd.read_csv(runners_csv) if runners_csv is not None else None
clampforce = pd.read_csv(clampforce_csv) if clampforce_csv is not None else None
filltime = pd.read_csv(filltime_csv) if filltime_csv is not None else None

batch_from_dfs = ij.Data.cover_rear.clampforce.for_inference_from_dfs(
    coordinates=coordinates,
    gates=gates,
    vgc=vgc,
    properties=properties,
    edges=edges,
    pack_holding=pack_holding,
    runner=runner,)

#%%
# 2. Model loading and prediciton methods
model = ij.Model.cover_rear.clampforce.from_name(MODEL_NAME)
params = ij.load_prams(MODEL_NAME)

# Max. Clamp Force prediction
max_predict = model.predict_max_clampforce(params,batch)

# Clamp Force vs Time + Matplotlib figure
profile_predict = model.predict_to_df(params,batch)
fig_predict = model.predict_to_fig(params,batch)

#%%
max_predict_wiht_dfs = model.predict_max_clampforce(params,batch_from_dfs)

#%%
# 3. Training

## 3.1 Train data processing
train_ds = [ij.Data.cover_rear.clampforce.for_train_from_dfs(
    coordinates=coordinates,
    gates=gates,
    vgc=vgc,
    properties=properties,
    edges=edges,
    pack_holding=pack_holding,
    runner=runner,
    filltime=filltime,
    clampforce=clampforce
)]*5

test_ds = train_ds

#%%
# training process
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(),
    params_dir='/home/workspace/samsung_2025/',
    params_name="test_cf_train"
)

new_params = trainer.fit(
    train_ds, test_ds, params, 
    opt_state=trainer.optimizer.init(params),
    epochs=2
)
# %% ----------------------------------------
