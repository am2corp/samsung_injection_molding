#%%
import os, sys

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import injection_simulation as ij
from injection_simulation.src import ij_types as ijt

from injection_simulation.src.pkg_module_tuple.DataSet import DataSetPhoneDeflection

import typing as tp

import numpy as np

#%%
MODEL_NAME = "PhoneDeflection_25.12"

#%%
model = ij.Model.phone.deflection.from_name(MODEL_NAME)
params = ij.load_prams(MODEL_NAME)
#%%

def load_data(sample_path:str,
            load_deflection:bool=False) -> DataSetPhoneDeflection:

    if load_deflection:
        ds = ij.Data.phone.deflection.for_train(
    sample_path=sample_path,
    )

    else:
        ds = ij.Data.phone.deflection.for_inference(
        sample_path=sample_path
        )

    batch = ds.subsample_product_nodes(n_prodcut_nodes=50_000,
                        k_nn_edges=20)
    
    return batch

def predict(batch:DataSetPhoneDeflection,
            save_path:str=None) -> ijt.Array[float,ijt.Shape['n_nodes, 1']]:

    deflection = model.predict(params,batch)

    if save_path is not None:
        model.predict_to_df(params,batch).to_csv(save_path)

    return deflection * 1e3

def plot_norm(coord: ijt.Array[float,ijt.Shape['n_nodes ,xyz']],
            deflection: ijt.Array[float,ijt.Shape['n_nodes, 1']],
            cmin:float=None,
            cmax:float=None,
            view_elev:float=90,
            view_azim:float=-90):
    
    norm = np.linalg.norm(deflection,axis=-1)

    return _plot_figure(
        coord=coord,
        value=norm,
        cmin=cmin,
        cmax=cmax,
        view_azim=view_azim,
        view_elev=view_elev
    )

def compute_accuracy(batch:DataSetPhoneDeflection,
                    predict:ijt.Array[float,ijt.Shape['n_nodes,1']]
                    ) -> float:
    
    gt = batch.node_deflection * 1e3
    error = np.linalg.norm(predict - gt,axis=-1) / np.linalg.norm(gt)

    return 1 - np.mean(error)

def plot_x_def(coord: ijt.Array[float,ijt.Shape['n_nodes ,xyz']],
            deflection: ijt.Array[float,ijt.Shape['n_nodes, 1']],
            cmin:float=None,
            cmax:float=None,
            view_elev:float=90,
            view_azim:float=-90):

    return _plot_figure(
        coord=coord,
        value=deflection[:,0],
        cmin=cmin,
        cmax=cmax,
        view_azim=view_azim,
        view_elev=view_elev
    )

def plot_y_def(coord: ijt.Array[float,ijt.Shape['n_nodes ,xyz']],
            deflection: ijt.Array[float,ijt.Shape['n_nodes, 1']],
            cmin:float=None,
            cmax:float=None,
            view_elev:float=90,
            view_azim:float=-90):

    return _plot_figure(
        coord=coord,
        value=deflection[:,1],
        cmin=cmin,
        cmax=cmax,
        view_azim=view_azim,
        view_elev=view_elev
    )

def plot_z_def(coord: ijt.Array[float,ijt.Shape['n_nodes ,xyz']],
            deflection: ijt.Array[float,ijt.Shape['n_nodes, 1']],
            cmin:float=None,
            cmax:float=None,
            view_elev:float=90,
            view_azim:float=-90):

    return _plot_figure(
        coord=coord,
        value=deflection[:,2],
        cmin=cmin,
        cmax=cmax,
        view_azim=view_azim,
        view_elev=view_elev
    )

def _plot_figure(coord: ijt.Array[float,ijt.Shape['n_nodes ,xyz']],
                value: ijt.Array[float,ijt.Shape['n_nodes, 1']],
                cmin:float=None,
                cmax:float=None,
                view_elev:float=90,
                view_azim:float=-90
                ) -> Figure:

    fig = plt.figure(figsize=(10, 8))
        
    ax = fig.add_subplot(111, projection='3d')

    scatter = ax.scatter(coord[:,0], coord[:,1], coord[:,2], 
                        c=value.flatten(), 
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
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.view_init(elev=view_elev, azim=view_azim)


    cbar = fig.colorbar(scatter, pad=0.02, ax=ax,orientation='horizontal',shrink=.5)
    cbar.set_label('Deflection (mm)')
    cbar_ax = cbar.ax
    max_val_str = f'Max={np.max(value):.3f}'
    min_val_str = f'Min={np.min(value):.3f}'

    cbar_ax.text(
        x=0.9,
        y=1.2,
        s=max_val_str,
        transform=cbar_ax.transAxes,
        ha='center',
        va='center',
        fontsize=10,
    )

    cbar_ax.text(
        x=0.1,
        y=1.2,
        s=min_val_str,
        transform=cbar_ax.transAxes,
        ha='center',
        va='center',
        fontsize=10,
    )

    return fig