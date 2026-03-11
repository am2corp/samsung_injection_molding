#%%
import os, sys

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import injection_simulation as ij
from injection_simulation.src import ij_types as ijt

from injection_simulation.src.viz_utils import save_filltime_solo_gif


import typing as tp

import numpy as np

#%%
MODEL_NAME = ij.MODEL_NAME_DICT["flowfront"]["cover_rear"]

model = ij.Model.cover_rear.flowfront.from_name(
    MODEL_NAME,
    model_select="bytearray"
)
params = ij.load_prams(MODEL_NAME)

#%%#
def load_data(sample_path:str,
            load_flowfront:bool=False) -> ij.base_data.FlowfrontBatchData:

    if load_flowfront:
        batch:ij.base_data.FlowfrontBatchData = ij.Data.cover_rear.flowfront.for_train(
            sample_path=sample_path
        ).to_batch()
    else:
        batch:ij.base_data.FlowfrontBatchData = ij.Data.cover_rear.flowfront.for_inference(
            sample_path=sample_path
        ).to_batch()

    return batch

#%%
def predict(batch:ij.base_data.FlowfrontBatchData,
            save_path:str=None):

    flowfront = model.predict(params,batch)

    if save_path is not None:
        model.predict_to_df(params,batch).to_csv(save_path)

    return flowfront

#%%
def plot_flowrfront(coord:ijt.Array[float,ijt.Shape['n_node,xyz']],
                    value:ijt.Array[float,ijt.Shape['n_node,1']]
                    ):
        
    fig = plt.figure(figsize=(10, 8))
        
    ax = fig.add_subplot(111, projection='3d')

    scatter = ax.scatter(coord[:,0], coord[:,1], coord[:,2], 
                        c=value.flatten(), 
                        cmap='inferno',
                        s=5,           
                        alpha=0.8,
                        )
    ax.set_aspect('equal')
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.view_init(elev=90, azim=-90)
    cbar = fig.colorbar(scatter, pad=0.02, ax=ax,orientation='horizontal',shrink=.5)
    cbar.set_label('Flow Front Tmeperature')

    return fig
    
def compute_accuracy(batch:ij.base_data.FlowfrontBatchData, predict:ijt.Array[float,ijt.Shape['n_node, 1']]) -> float:

    gt = batch.temperature.flatten() * 200 + 360 #scaling
    
    return 1 - np.linalg.norm(gt - predict.flatten()) / np.linalg.norm(gt)