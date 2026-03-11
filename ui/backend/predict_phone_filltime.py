#%%

import os, sys

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import numpy as np

#%%
import injection_simulation as ij
from injection_simulation.src import ij_types as ijt

from injection_simulation.src.pkg_module_tuple.DataSet import DataSetPhoneFillTimeFull

from injection_simulation.src.viz_utils import save_filltime_solo_gif

import typing as tp

#%%
MODEL_NAME = "PhoneFillTime_25.12"
#%%

model = ij.Model.phone.filltime.from_name(MODEL_NAME)
params = ij.load_prams(MODEL_NAME)
#%%

def load_data(sample_path:str,
                load_filltime:bool=False) -> DataSetPhoneFillTimeFull:

    if load_filltime:
        ds = ij.Data.phone.filltime.for_train(
    sample_path=sample_path,
    )

    else:
        ds = ij.Data.phone.filltime.for_inference(
        sample_path=sample_path
        )

    batch = ds.subsample_product_nodes(n_prodcut_nodes=50_000,
                        k_nn_edges=20)
    
    return batch

def predict(batch:DataSetPhoneFillTimeFull,
            save_path:str = None) -> tp.Tuple[ijt.Array[float,ijt.Shape['n_nodes, 1']],ijt.Array[float,ijt.Shape['n_nodes, 1']]]:

    runner_filltime,product_filltime = model.predict(params,batch)

    if save_path is not None:
        model.predict_to_df(params,batch).to_csv(save_path)

    return runner_filltime,product_filltime

def compute_accuracy(predict: tp.Tuple[ijt.Array[float,ijt.Shape['n_nodes, 1']],ijt.Array[float,ijt.Shape['n_nodes, 1']]],
                    batch:DataSetPhoneFillTimeFull) -> float:
    
    predicts = np.concatenate(predict,axis=0).flatten()
    gts = np.concatenate([batch.runner_filltime,batch.product_filltime],axis=0).flatten()

    return 1 - np.linalg.norm(predicts - gts) / np.linalg.norm(gts)

def plot_figure(coord: ijt.Array[float,ijt.Shape['n_nodes ,xyz']],
                filltime: ijt.Array[float,ijt.Shape['n_nodes, 1']],
                cmin:float=None,
                cmax:float=None,
                view: tuple = (90,0,90),
                ) -> Figure:

    fig = plt.figure(figsize=(10, 8))
        
    ax = fig.add_subplot(111, projection='3d')

    if cmin is None:
        cmin = np.min(filltime)

    if cmax is None:
        cmax = np.max(filltime)

    scatter = ax.scatter(coord[:,0], coord[:,1], coord[:,2], 
                        c=filltime.flatten(), 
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

def creat_gif(batch:DataSetPhoneFillTimeFull,
            predict:ijt.Array[float,ijt.Shape['n_node,1']],
            save_path:str):
    pos = np.concatenate([batch.runner_coordinates,batch.product_coordinates],axis=0)
    predict = np.concatenate([predict[0],predict[1]],axis=0)

    save_filltime_solo_gif(save_path=save_path,
                            prediction=predict,
                            pos=pos,
                            dt=0.01,
                            duration=350)