# %% ----------------------------------------
SAMPLE_NAME = "008_65du7000_16_130_tr1_680cc.sdy"
SAMPLE_DIR = '/home/data/samsung/data_for_learning/cover_rear'
MODEL_NAME = "03_filltime_cover_rear_distfeatures"
GIF_SAVE_DIR = f"./visualize_results/{MODEL_NAME}_{SAMPLE_NAME}"
# %% ----------------------------------------
import injection_simulation as ij

import pandas as pd
#%%
# 1. Data processing
batch:ij.base_data.FilltimeBatchData = ij.Data.cover_rear.filltime.for_inference(
    sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}"
).to_batch(with_features=True)

#%%
# 1.1 Loading from dataframes
sample_path = f"{SAMPLE_DIR}/{SAMPLE_NAME}"
coordinates = pd.read_csv(f"{sample_path}/coordinates.csv")
runner = pd.read_csv(f'{sample_path}/runners.csv')
properties = pd.read_csv(f"{sample_path}/property.csv")
gate= pd.read_csv(f'{sample_path}/gates.csv')
vgc = pd.read_csv(f'{sample_path}/valve_gate_controllers.csv')
filltime = pd.read_csv(f'{sample_path}/filltime.csv')

batch_from_dfs = ij.Data.cover_rear.filltime.for_inference_from_dfs(
    df_xyz=coordinates,
    df_meta=properties,
    df_gate=gate,
    df_vgc=vgc,
    df_runner=runner,
).to_batch(with_features=True)

# %% ----------------------------------------
# 2. Model loading and predictions
model = ij.Model.cover_rear.filltime.from_name(MODEL_NAME,
                                            model_select='bytearray')
params = ij.load_prams(MODEL_NAME)

#%%
predict = model.predict(params=params,batch=batch)
predict_df = model.predict_to_df(params=params,batch=batch)
predict_figs = model.predict_to_figs(params,batch)
last_snapshot = predict_figs[-1]

#%%
predict_from_dfs = model.predict(params=params,batch=batch_from_dfs)
predict_figs_from_dfs = model.predict_to_figs(params,batch)
last_snapshot_from_dfs = predict_figs_from_dfs[-1]

# %% ----------------------------------------
# 3. Training
## 3.1 training data processing
model = ij.Model.cover_rear.filltime.from_name(MODEL_NAME,
                                            model_select='bytearray_for_train_10000')

#%%
train_ds = [ij.Data.cover_rear.filltime.for_train_from_dfs(df_xyz=coordinates,
    df_meta=properties,
    df_gate=gate,
    df_vgc=vgc,
    df_runner=runner,
    df_tempff=None,
    df_time=filltime).to_batch(with_features=True)] * 5
test_ds = train_ds
#%%
# 3.2 Training process
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(),
    params_dir='/home/workspace/samsung_2025/',
    params_name="test_tv_ft_train"
)

new_params = trainer.fit(
    train_ds, test_ds, params, 
    opt_state=trainer.optimizer.init(params),
    epochs=2
)