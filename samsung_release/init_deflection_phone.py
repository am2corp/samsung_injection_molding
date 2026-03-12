# %% ----------------------------------------
import injection_simulation as ij
import os
import pandas as pd
import jax

# %%
SAMPLE_NAME = "sm_a156e_rear_semi_4_resin_300_pack_60.sdy"
SAMPLE_DIR = "/home/data/samsung/data_for_learning/cell_phone"
MODEL_NAME = "PhoneDeflection_25.12"

model = ij.Model.phone.deflection.from_name(MODEL_NAME)
# 가중치 초기화에 Batch 데이터 필요
ds = ij.Data.phone.deflection.for_train(sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}")
batch = ds.subsample_product_nodes(n_prodcut_nodes=50_000, k_nn_edges=20)

#%%
# 가중치 초기화
params_init = model.model.init(
    rngs=jax.random.PRNGKey(0),
    grid_density=batch.grid_density,
    grid_coordinates=batch.grid_coordinates,
    distance=batch.node_distance,
    senders=batch.senders,
    receivers=batch.receivers,
    n2g_receivers=batch.grid_id_receivers,
    n2g_senders=batch.product_id_senders,
    coordinates=batch.node_coordinates,
    properties=batch.properties
)