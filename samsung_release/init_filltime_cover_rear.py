# %%
import injection_simulation as ij
import jax

# %%
SAMPLE_NAME = "008_65du7000_16_130_tr1_680cc.sdy"
SAMPLE_DIR = "/home/data/samsung/data_for_learning/cover_rear"
MODEL_NAME = "03_filltime_cover_rear_distfeatures"

model = ij.Model.cover_rear.filltime.from_name(MODEL_NAME)
# 가중치 초기화에 Batch 데이터 필요
batch = ij.Data.cover_rear.filltime.for_train(
    sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}",
).to_batch(with_features=True)

# %%
params_init = model.model.init(
    rngs=jax.random.PRNGKey(0),
    properties=batch.properties,
    node_position=batch.node_position,
    gates=batch.gates,
    density=batch.density,
    init_dist=batch.init_dist
)
