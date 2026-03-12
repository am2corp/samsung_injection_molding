#%%
import injection_simulation as ij
import jax

#%%
SAMPLE_NAME = "008_65du7000_16_130_tr1_680cc.sdy"
SAMPLE_DIR = '/home/data/samsung/data_for_learning/cover_rear'
MODEL_NAME = "CoverRearClampForce_25.12"

model = ij.Model.cover_rear.clampforce.from_name(MODEL_NAME)
# 가중치 초기화에 Batch 데이터 필요
batch = ij.Data.cover_rear.clampforce.for_train(
    sample_path=f"{SAMPLE_DIR}/{SAMPLE_NAME}"
)

#%%
params_init = model.model.init(rngs=jax.random.PRNGKey(0),
                            gate_area=batch.gate_area,
                            gate_coord=batch.gate_coordinates,
                            gate_init_id=batch.gate_init_idx,
                            gate_init_state=batch.gate_init_state,
                            gate_last2bound=batch.gate_last2bound,
                            gate_times=batch.gate_times,
                            node_gate_id=batch.node2gate_idx,
                            node_thickness=batch.node_thickness,
                            properties=batch.properties
                            )