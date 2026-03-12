#%%
import os, sys

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import injection_simulation as ij
from injection_simulation.src import ij_types as ijt

from injection_simulation.src.viz_utils import save_filltime_solo_gif

from injection_simulation.src.data import FilltimeSampleData, FilltimeBatchData

import typing as tp

import numpy as np

#%%
# MODEL_NAME = "03_filltime_cover_rear_distfeatures"
# PARAM_NAME = "2601_filltime_cover_rear_distfeatures"
MODEL_NAME = "2601_filltime_cover_rear_distfeatures"
model = ij.Model.cover_rear.filltime.from_name(MODEL_NAME)
# params = ij.load_prams(PARAM_NAME)
params = ij.load_prams(MODEL_NAME)

#%%#
def load_data(sample_path:str,
            load_filltime=False) -> FilltimeBatchData:

    if load_filltime:
        ds = ij.Data.cover_rear.filltime.for_train(
        sample_path=sample_path
        )
    else:
        ds = ij.Data.cover_rear.filltime.for_inference(
        sample_path=sample_path
        )
    
    batch = ds.to_batch(with_features=True)

    return batch

#%%
def predict(batch:FilltimeBatchData,
            save_path:str=None):

    filltime = model.predict(params,batch,post_process=True)

    if save_path is not None:
        model.predict_to_df(params,batch).to_csv(save_path)

    return filltime

#%%
def creat_gif(batch:FilltimeBatchData,
            predict:ijt.Array[float,ijt.Shape['n_node,1']],
            save_path:str):
    
    save_filltime_solo_gif(save_path=save_path,
                            prediction=predict[0],
                            pos=batch.node_position[0],
                            gate_pos=batch.gates[0,:,:3])

#%%
def get_last_fig(batch:FilltimeBatchData,
            predict:ijt.Array[float,ijt.Shape['n_node,1']],
            cmin:float=None,
            cmax:float=None,
            view: tuple = (90,0,90),):
    
    coord = batch.node_position[0]

    fig = plt.figure(figsize=(10, 8))
        
    ax = fig.add_subplot(111, projection='3d')

    if cmin is None:
        cmin = np.min(predict)

    if cmax is None:
        cmax = np.max(predict)

    scatter = ax.scatter(coord[:,0], coord[:,1], coord[:,2], 
                        c=predict.flatten(), 
                        cmap='turbo',
                        s=5,           
                        alpha=0.8,
                        vmin=cmin,
                        vmax=cmax,
                        )
    ax.set_aspect('equal')
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.axis("off")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.view_init(elev=view[0], azim=view[1], roll=view[2])
    cbar_ticks = np.linspace(cmin, cmax, num=6)
    cbar = fig.colorbar(scatter, pad=0.02, ax=ax,orientation='horizontal',shrink=.5, ticks=cbar_ticks, format='%.3f')

    cbar.set_label('Fill Time (s)')

    return fig

#%%
def compute_accuracy(batch:FilltimeBatchData, predict:ijt.Array[float,ijt.Shape['n_node, 1']]) -> float:

    gt = batch.filltime.flatten()
    
    return 1 - np.linalg.norm(gt - predict.flatten()) / np.linalg.norm(gt)