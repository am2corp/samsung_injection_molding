"""
Train and export the gate-trigger fill-time model used by CoverRearClampForce.

Why this model exists
---------------------
The CoverRearClampForce model needs to know *when* each valve gate opens.
Sequential valve gates are opened by a trigger: when the melt front reaches the
trigger node (`AtNodeNo` in valve_gate_controllers.csv), the gate opens after
`DelayTime`. At inference we don't have the fill-time field, so we predict the
fill time at each trigger node with a small XGBoost regressor.

Features (one row per trigger node)    Target
-----------------------------------    ------
0. distance to the nearest gate        fill time at the trigger node
   that is open from the start
1. DelayTime of the valve controller
2. flow rate (first column of property.csv)

!! The feature order must match `DataSetValveTrigger.from_dfs` in
   injection_simulation/src/pkg_module_tuple/DataSet/CoverRearClampForce/,
   which builds the same features at inference time.

Settings: configs/CoverRearClampForce_TriggerTime/config.yaml
Output:   samsung_release/test_scripts/models/<output_name>  (XGBoost json)
          Copy it to injection_simulation/src/serialized_model/ for inference.
"""
# %% ---------------------------------------- paths & environment
import os, sys
from pathlib import Path

# injection_simulation imports JAX on load: pin the GPU and avoid preallocation
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

ROOT_DIR = Path(__file__).parent.parent
RELEASE_DIR = ROOT_DIR / 'samsung_release'
sys.path.append(str(RELEASE_DIR))

CONFIG_DIR = Path(__file__).parent / 'configs' / 'CoverRearClampForce_TriggerTime'
MODEL_DIR = RELEASE_DIR / 'test_scripts/models'

# %% ---------------------------------------- imports
import json
import typing as tp
import warnings
from glob import glob

import numpy as np
import yaml
import xgboost as xgb
import matplotlib.pyplot as plt
from tqdm import tqdm

from injection_simulation.src.pkg_module_tuple.RawData import RawDataForClampForce

# %% ---------------------------------------- config & train/test split
with open(CONFIG_DIR / 'config.yaml') as f:
    config = yaml.safe_load(f)

with open(CONFIG_DIR / config['split_file']) as f:
    split = json.load(f)

train_names = set(split['train_list'])
test_names = set(split['test_list'])

sample_paths = sorted(glob(f"{config['sample_folder']}/*.sdy"))
train_paths = [p for p in sample_paths if Path(p).name in train_names]
test_paths = [p for p in sample_paths if Path(p).name in test_names]

output_path = MODEL_DIR / config['output_name']

print(f"train samples: {len(train_paths)} / test samples: {len(test_paths)}")

# %% ---------------------------------------- feature extraction
def load_raw_data(sample_dir: str) -> RawDataForClampForce:
    """Read the CSV files of one simulation sample (.sdy folder)."""
    csv = lambda name: str(Path(sample_dir) / name)
    return RawDataForClampForce.from_files(
        coordinates_csv=csv('coordinates.csv'),
        gates_csv=csv('gates.csv'),
        vgc_csv=csv('valve_gate_controllers.csv'),
        edges_csv=csv('edges.csv'),
        properties_csv=csv('property.csv'),
        runners_csv=csv('runners.csv'),
        filltime_csv=csv('filltime.csv'),
        pack_holding_csv=csv('pack_holding_control.csv'),
        clampforce_csv=csv('clampforce.csv'),
    )


def extract_trigger_features(raw: RawDataForClampForce) -> tp.Tuple[np.ndarray, np.ndarray]:
    """
    Build (features, target) for every triggered valve gate of one sample.

    Returns
    -------
    features : (n_triggers, 3)  [dist_to_initial_gate, delay_time, flow_rate]
    target   : (n_triggers, 1)  fill time at the trigger node
    """
    vgc = raw.vgc

    # Valve controllers opened by a trigger node (AtNodeNo == -1 means no trigger)
    triggered = vgc[vgc['AtNodeNo'] != -1]
    trigger_node_ids = triggered['AtNodeNo'].values
    trigger_coords = raw.coordinates.loc[trigger_node_ids].values          # (n_triggers, 3)

    # Gates that are already open at t=0
    initial_valves = vgc[vgc['InitialStateOfValveGate'] == 1]['Name']
    is_initial_gate = np.isin(raw.gates['ValveGateController'], initial_valves)
    initial_gate_coords = raw.gates[is_initial_gate][['X', 'Y', 'Z']].values  # (n_init, 3)

    # Feature 0: distance from each trigger node to its nearest initially-open gate
    dist = np.linalg.norm(initial_gate_coords[None] - trigger_coords[:, None], axis=-1)
    dist_to_initial_gate = dist.min(axis=1)

    # Feature 1: delay between the trigger and the gate opening
    delay_time = triggered['DelayTime'].values

    # Feature 2: flow rate, a per-sample constant
    flow_rate = np.full(len(trigger_node_ids), raw.properties.iloc[0, 0])

    features = np.stack([dist_to_initial_gate, delay_time, flow_rate], axis=-1)
    target = raw.filltime.loc[trigger_node_ids].values

    return features, target


def build_dataset(sample_paths: tp.List[str]) -> tp.Tuple[np.ndarray, np.ndarray]:
    """Stack trigger features/targets of all samples. Unreadable samples are skipped with a warning."""
    features, targets, failed = [], [], []

    for path in tqdm(sample_paths):
        try:
            x, y = extract_trigger_features(load_raw_data(path))
        except Exception as e:
            failed.append(path)
            warnings.warn(f"Skipping sample {Path(path).name}: {type(e).__name__}: {e}")
            continue
        features.append(x)
        targets.append(y)

    if failed:
        warnings.warn(f"{len(failed)}/{len(sample_paths)} samples failed to load and were skipped.")

    return np.concatenate(features), np.concatenate(targets)

# %% ---------------------------------------- build datasets
X_train, y_train = build_dataset(train_paths)
X_test, y_test = build_dataset(test_paths)

print(f"train triggers: {len(X_train)} / test triggers: {len(X_test)}")

# %% ---------------------------------------- train
model = xgb.XGBRegressor(**config.get('xgb', {}))
model.fit(X_train, y_train)

# %% ---------------------------------------- evaluate on the test split
y_pred = model.predict(X_test)
y_true = np.ravel(y_test)

mae = np.mean(np.abs(y_pred - y_true))
r2 = 1 - np.sum((y_pred - y_true) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
print(f"test MAE: {mae:.4f} s / R2: {r2:.4f}")

lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
plt.scatter(y_true, y_pred, s=8)
plt.plot(lim, lim, 'k--', lw=1)
plt.xlabel('true trigger fill time')
plt.ylabel('predicted trigger fill time')
plt.title(f'Test split (MAE={mae:.3f}, R2={r2:.3f})')
plt.show()

# %% ---------------------------------------- export
model.save_model(output_path)
print(f"saved: {output_path}")
