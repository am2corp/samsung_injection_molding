#%%
import os, sys

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import injection_simulation as ij
from injection_simulation.src import ij_types as ijt

from injection_simulation.src.pkg_module_tuple.DataSet import DataSetClampForceSeq

import typing as tp

import numpy as np

#%%
MODEL_NAME = "CoverRearClampForce_25.12"

model = ij.Model.cover_rear.clampforce.from_name(MODEL_NAME)
params = ij.load_prams(MODEL_NAME)

#%%#
def load_data(sample_path:str,
            load_clampforce: bool = False) -> DataSetClampForceSeq:

    if load_clampforce:
        ds = ij.Data.cover_rear.clampforce.for_validation(
            sample_path=sample_path
        )

    else:
        ds = ij.Data.cover_rear.clampforce.for_inference(
        sample_path=sample_path
        )

    return ds

#%%
def predict_max(batch:DataSetClampForceSeq):

    max_calmpforce, _ = model.predict_max_clampforce(params,batch)

    return max_calmpforce

#%%
def save_prediction_profile(batch:DataSetClampForceSeq,
                            save_path:str) -> None:
    model.predict_to_df(params,batch).to_csv(save_path)

#%%
def plot_clampforce_profile(batch:DataSetClampForceSeq) -> Figure:
    
    predict = model.predict(params=params,batch=batch)

    fig,ax = plt.subplots()

    ax.plot(batch.timestamp,predict.flatten(),'-o',label='predict')
    ax.set_xlim(0,10)
    ax.set_title('Clamp Force')
    ax.legend()

    return fig

#%%
def compute_accuracy(max_predict:float,
                    batch:DataSetClampForceSeq,
                    ) -> tp.Tuple[float,float]:

        max_value = np.max(batch.clampforce_raw[:,1])
        accu_max = 1 - (np.abs(max_predict - max_value) / np.abs(max_value))

        return accu_max