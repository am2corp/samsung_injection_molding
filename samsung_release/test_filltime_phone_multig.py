# %% ----------------------------------------
MODEL_NAME = "PhoneFillTime_25.12"

# %% ----------------------------------------
import injection_simulation as ij
import jax

# %% ----------------------------------------
# 1. data processing

# sample_path = 'data/NewData/0211_MX_AICAE_Deco.mpi/cae_front_deco_main_c1_022t_3d.sdy'
sample_path = '/home/code/samsung_export_release_split_2026/samsung_release/data/NewData/phone_rear_fill_time/q8_front_deco_main_c1_024t_c1_1_1.sdy'


# 샘플 폴더에 gates.csv 파일 필요
batch = ij.Data.phone.filltime.for_train_with_gates(
    sample_path=sample_path
).subsample_product_nodes(n_prodcut_nodes=50_000,k_nn_edges=20)

#%%
# 2. Model loading and different predictions
model = ij.Model.phone.filltime.from_name(MODEL_NAME)
# params = model.model.init(MODEL_NAME)
params = model.model.init(
    rngs=jax.random.PRNGKey(0),
    runner_dist=batch.runner_distance,
    runner_features=batch.runner_features,
    runner_edge_features=batch.runner_edge_features,
    runner_receivers=batch.runner_receivers,
    runner_senders=batch.runner_senders,
    linker_run_prod_idx=batch.linker_run_prod_idx,
    properties=batch.properties,
    product_linker_features=batch.product_linker_features,
    product_coordinates=batch.product_coordinates,
    product_distance=batch.product_distance,
    product_senders=batch.product_senders,
    product_receivers=batch.product_receivers,
    n2g_receivers=batch.grid_id_receivers,
    n2g_senders=batch.product_id_senders,
    grid_coordinates=batch.grid_coordinates,
    grid_density=batch.grid_density,
)


#%%
# Prediction using dataframes
predict = model.predict(params,batch)

#%%
# 3.2 training process
trainer = ij.train_utils.Trainer(
    loss_fn=model.loss_fn,
    optimizer=ij.train_utils.get_adam(lr=5*1e-4),
    params_dir='test_scripts/test_results',
    params_name="train_test_phone_filltime"
)

new_params = trainer.fit(
    [batch], [batch], params, 
    opt_state=trainer.optimizer.init(params),
    epochs=1
)
