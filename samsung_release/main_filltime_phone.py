# %% ----------------------------------------
SAMPLE_NAME = "sm_a156e_rear_semi_4_resin_300_pack_60.sdy"
SAMPLE_DIR = '/home/data/samsung/data_for_learning/cell_phone'
MODEL_NAME = "PhoneFillTime_25.12"

# %% ----------------------------------------
import injection_simulation as ij
import pandas as pd
import jax
# %% ----------------------------------------
# 1. Inference data processing
ds = ij.Data.phone.filltime.for_inference(
    sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}"
)
batch = ds.subsample_product_nodes(n_prodcut_nodes=50_000,
                    k_nn_edges=20)

#%% 1.1  Loading data from dataframes
sample_path = f"{SAMPLE_DIR}/{SAMPLE_NAME}"
coordinates = pd.read_csv(f"{sample_path}/coordinates.csv")
runner_df = pd.read_csv(f"{sample_path}/runnerElement.csv")
tset_df = pd.read_csv(f"{sample_path}/tcode_runner.csv")
edges = pd.read_csv(f"{sample_path}/edges.csv")
properties = pd.read_csv(f"{sample_path}/property.csv")

batch_from_dfs = ij.Data.phone.filltime.for_inference_from_dfs(
    coordinates=coordinates,
    edges=edges,
    properties=properties,
    runner_element=runner_df,
    tcode_runner=tset_df
).subsample_product_nodes(n_prodcut_nodes=50_000,k_nn_edges=20)

#%%
# 2. Model loading and different predictions
model = ij.Model.phone.filltime.from_name(MODEL_NAME)
params = ij.load_prams(MODEL_NAME)
predict = model.predict(params,batch)
predict_df = model.predict_to_df(params,batch)
predict_figs = model.predict_to_figs(params,batch)

#%%
# Prediction using dataframes
predict_from_dfs = model.predict(params,batch_from_dfs)
predict_figs_from_dfs = model.predict_to_figs(params,batch_from_dfs)

#%%
# 3. Training

## 3.1 Train data processing
train_ds = [ij.Data.phone.filltime.for_train(
    sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}"
).subsample_product_nodes(n_prodcut_nodes=50_000, k_nn_edges=20)]*5

test_ds = [ij.Data.phone.filltime.for_train(
    sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}"
).subsample_product_nodes(n_prodcut_nodes=50_000, k_nn_edges=20)]*2

#%%
# 3.2 training process
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(),
    # params_dir=ij.PARAMS_DIR,
    params_dir='/home/workspace/samsung_2025/',
    params_name="train_test_phone_filltime"
)

new_params = trainer.fit(
    train_ds, test_ds, params, 
    opt_state=trainer.optimizer.init(params),
    epochs=2
)