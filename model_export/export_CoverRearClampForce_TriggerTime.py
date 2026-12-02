# %%
import os, sys

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

sys.path.append('/home/code/samsung_SuperFastAccurateInjectionSimulation')
os.chdir('/home/code/samsung_SuperFastAccurateInjectionSimulation/modeling/exp_ClampForceModel')

from pathlib import Path
from glob import glob
import typing as tp

# %%
from src.pkg_module_tuple import Array, Shape
from src.pkg_module_tuple.DataSet import (
    DataSetClampForceSeq,
)

from src.pkg_module_tuple.RawData import RawDataForClampForce

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import pickle
import json
import yaml
from tqdm import tqdm

from functools import partial

from glob import glob

import xgboost as xgb

#%%
with open('config.yaml') as f:
    config = yaml.load(f,Loader=yaml.FullLoader)

SAMPEL_FOLDER = config['sample_folder']

sample_paths = sorted(glob(f"{SAMPEL_FOLDER}/*.sdy"))

with open('train_test_list.json','r') as f:
    json_file = json.load(f)

    train_names = json_file['train_list']
    test_names = json_file['test_list']

    sample_names = train_names + test_names

train_paths = [p for p in sample_paths if Path(p).name in train_names]
test_paths = [p for p in sample_paths if Path(p).name in test_names]

#%%
def collect_trigger_data(ds:RawDataForClampForce):

    coordinates = ds.coordinates
    vgc = ds.vgc
    trigger_raw_id = vgc[vgc['AtNodeNo']!=-1]['AtNodeNo'].values

    trigger_coord = coordinates.loc[trigger_raw_id]

    init_valve = vgc[vgc['InitialStateOfValveGate']==1]['Name']

    init_gates = ds.gates[np.isin(ds.gates['ValveGateController'],init_valve)][['X','Y','Z']]

    dist = np.linalg.norm(init_gates.values[None] - trigger_coord.values[:,None],axis=-1)

    trigger_min_dist = np.min(dist,axis=1)
    delay = vgc[vgc['AtNodeNo']!=-1]['DelayTime']
    flowrate = np.full(shape=trigger_min_dist.shape[0],fill_value=ds.properties.iloc[0,0])

    valve_input = np.stack([trigger_min_dist,delay,flowrate],axis=-1)
    trigger_ft = ds.filltime.loc[trigger_raw_id].values

    return valve_input, trigger_ft

#%%
def create_xy(sample_paths: tp.List[str]):

    trigger_inputs = list()
    trigger_ft = list()

    for path in tqdm(sample_paths):
        try:
            raw_data = RawDataForClampForce.from_files(
                        coordinates_csv=path + '/coordinates.csv',
                        gates_csv=path + '/gates.csv',
                        vgc_csv=path +'/valve_gate_controllers.csv',
                        edges_csv = path+'/edges.csv',
                        properties_csv=path+'/property.csv',
                        runners_csv=path+'/runners.csv',
                        filltime_csv=path+'/filltime.csv',
                        pack_holding_csv=path+'/pack_holding_control.csv',
                        clampforce_csv=path+'/clampforce.csv')

            trigger_in, trigger_out = collect_trigger_data(raw_data)

            trigger_inputs.append(trigger_in)
            trigger_ft.append(trigger_out)
        
        except:
            pass

    X = np.concatenate(trigger_inputs)
    y = np.concatenate(trigger_ft)

    return X,y

#%%
X_train, y_train = create_xy(sample_paths=train_paths)

#%%
X_test, y_test = create_xy(sample_paths=test_paths)

#%%
model = xgb.XGBRegressor()
model.fit(X_train,y_train)

#%%
y_hat = model.predict(X_test)
plt.scatter(y_test,y_hat)

#%%
model.save_model('filltime_predict_xgb.json')