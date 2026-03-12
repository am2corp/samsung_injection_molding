# %% ----------------------------------------
SAMPLE_NAME = "sm_a156e_rear_semi_4_resin_300_pack_60.sdy"
SAMPLE_DIR = "/home/data/samsung/data_for_learning/cell_phone"
MODEL_NAME = "PhoneFillTime_25.12"

# %% ----------------------------------------
import injection_simulation as ij
import os
import pandas as pd
import jax

# %% ----------------------------------------
ds = ij.Data.phone.filltime.for_train(sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}")
batch = ds.subsample_product_nodes(n_prodcut_nodes=50_000, k_nn_edges=20)
model = ij.Model.phone.filltime.from_name(MODEL_NAME)

# %%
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