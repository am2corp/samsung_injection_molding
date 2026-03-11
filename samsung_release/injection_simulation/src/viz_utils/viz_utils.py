# %% ----------------------------------------
import matplotlib as mpl
from matplotlib.figure import Figure
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from tqdm import tqdm

import numpy as np

import glob
from PIL import Image
import io

from jaxtyping import Float,Array,Bool,Int
from typing import Optional, List
# %% ----------------------------------------
from injection_simulation.src import ij_types as ijt
from injection_simulation.src.data.dataset import BatchData
from injection_simulation.src.data.dataset_filltime import FilltimeBatchData
# %% ----------------------------------------

def make_fig(pos:           Float[Array,"N 3"],
             prediction:    Float[Array,"N"],
             gt:            Float[Array,"N"],
             gate_position: Float[Array,"M 3"],
             selected_idx:  Optional[Int[Array,"K"]] = None, 
             init_gate:     Optional[Bool[Array,"L"]] = None, 
             gate_mask:     Optional[Bool[Array,"M"]] = None,
             vmin:          Optional[float] = None,
             vmax:          Optional[float] = None,
             colorbar:      Optional[bool] = False
) -> Figure:
    
    fig = plt.figure(figsize=(16,9))

    # Initialize scatters
    ax1 = fig.add_subplot(121,projection='3d')
    ax2 = fig.add_subplot(122,projection='3d')
    ax1.axis('off')
    ax2.axis('off')
    ax = [ax1,ax2]

    ax1.view_init(45,90)
    ax2.view_init(45,90)

    x, y, z = pos[:,0],pos[:,1],pos[:,2]

    # Plot gater position
    gate_x = gate_position[:,0]
    gate_y = gate_position[:,1]
    gate_z = gate_position[:,2]
    
    sub_gate_x = gate_x 
    sub_gate_y = gate_y
    sub_gate_z = gate_z

    if not(selected_idx is None):
        sub_gate_x = gate_position[selected_idx,0]
        sub_gate_y = gate_position[selected_idx,1]
        sub_gate_z = gate_position[selected_idx,2]

    gate_color = np.where(init_gate,'green','black').tolist()
    gate_color = np.where(gate_mask,'red',gate_color).tolist()

    # Figure and color setting
    if (vmin is None):
        vmin = np.min(gt)
    if (vmax is None):
        vmax = np.max(gt)

    cmap = mpl.cm.plasma
    norm = mpl.colors.Normalize(vmin=vmin,vmax=vmax)
    color_mapper = mpl.cm.ScalarMappable(norm = norm, cmap = cmap)
    
    if colorbar:
        fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),
                    ax = ax, 
                    orientation = 'horizontal',
                    shrink = 0.8)

    sc1 = ax1.scatter(x, y, z, c= color_mapper.to_rgba(prediction),s = 1)
    sc2 = ax2.scatter(x, y, z, c= color_mapper.to_rgba(gt),s = 1)

    sc1 = ax1.scatter(sub_gate_x,sub_gate_y,sub_gate_z + 0.15, 
                      c = gate_color,s= 200,marker='d',alpha=.9,ec='black',lw=2)
    sc2 = ax2.scatter(gate_x,gate_y,gate_z + 0.15, 
                      c = gate_color,s= 200,marker='d',alpha=.9,ec='black',lw=2)

    ax1.set_aspect('equal')
    ax2.set_aspect('equal')

    return fig

def plot_fig_solo(
    pos,
    prediction,
    gate_position,
    selected_idx = None,
    init_gate = None,
    gate_mask: Optional[Bool[Array,"M"]] = None,
    vmin = None,
    vmax = None,
    colorbar = True
) -> mpl.figure.Figure:
    
    fig,ax = plt.subplots(figsize=(16,9),subplot_kw={"projection":'3d'},constrained_layout=True)

    # Initialize scatters
    ax.axis('off')
    ax.view_init(45,90)

    x, y, z = pos[:,0],pos[:,1],pos[:,2]

    # Plot gater position
    gate_x = gate_position[:,0]
    gate_y = gate_position[:,1]
    gate_z = gate_position[:,2]

    if not(selected_idx is None):
        gate_x = gate_position[selected_idx,0]
        gate_y = gate_position[selected_idx,1]
        gate_z = gate_position[selected_idx,2]

    gate_color = np.where(init_gate,'green','black').tolist()
    gate_color = np.where(gate_mask,'red',gate_color).tolist()

    # Figure and color setting
    if (vmin is None):
        vmin = np.min(prediction)
    if (vmax is None):
        vmax = np.max(prediction)

    cmap = mpl.cm.plasma
    norm = mpl.colors.Normalize(vmin=vmin,vmax=vmax)
    color_mapper = mpl.cm.ScalarMappable(norm = norm, cmap = cmap)
    
    if colorbar:
        fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),
                    ax = ax, 
                    orientation = 'horizontal',
                    shrink = 0.8)
    
    sc = ax.scatter(x, y, z, c= color_mapper.to_rgba(prediction),s = 1)
    sc = ax.scatter(gate_x,gate_y,gate_z + 0.15, c = gate_color,s= 200,marker='d',alpha=0.8)

    ax.set_aspect('equal')

    return fig

def make_gif(save_dir:      str,
            output_name:   str,
            duration: int = 500
            ) -> None:
    file_names = [x for x in glob.glob(f"{save_dir}/*.png")]
    file_names = sorted(file_names)

    images = list()
    for png_files in file_names:
        buf = png_files
        images.append(Image.open(buf))

    images[0].save(f"{save_dir}/{output_name}.gif",
                save_all=True, 
                append_images=images[1:],
                duration=duration, loop=0)

def make_plotly(
        pos:    Float[Array,"N D"],
        value:  Float[Array,"N"]
) -> go.Figure:
    
    sc = go.Scatter3d(
        x = pos[:,0],
        y = pos[:,1],
        z = pos[:,2],

        mode = 'markers',
        marker = dict(
            size = 2,
            color = value
            )
        )
    
    return go.Figure([sc],layout=dict(scene = dict(aspectmode='data')))
# %% ----------------------------------------
def make_temp_solo_figs(
    predict: ijt.Array[float, ijt.Shape["time elem_idx 1"]], # Float[Array,"N T 1"],
    batch: BatchData,
    valve_mask: ijt.Array[float, ijt.Shape["time gate_idx 1"]], # Float[Array,"N T 1"],
    temp_min: float,
    temp_max: float
) -> List[Figure]:

    # print(predict.shape[1] - 1, batch['valve_mask'].shape)
    
    solo_figs = list()
    N = predict.shape[0]

    for ti in tqdm(range(N),desc="make_fig",total=N):
        fig = plot_fig_solo(
            pos=batch.node_position[0,...],      
            prediction=predict[ti,:,0],
            gate_position=batch.valve_position[0,...], 
            gate_mask=valve_mask[ti,:,0], 
            vmin = temp_min,
            vmax = temp_max,
            colorbar = False
        )
        fig.set_size_inches(12, 9, forward=True)
        plt.title(f"t={batch.ts[ti]}")
        solo_figs.append(fig)
        plt.close()

    return solo_figs
# %% ----------------------------------------
def make_filltime_solo_figs(
    prediction: ijt.Array[float, ijt.Shape["batch node_idx 1"]],
    batch: FilltimeBatchData,
    view: tuple = (90,0,90)
) -> List[Figure]:

    fig_ls = list()

    pos = batch.node_position
    gate_pos = batch.gates[0,:,:3]
    
    max_t = np.max(prediction)
    dt = 0.1
    N_step = int(max_t//dt) + 1
    for i in tqdm(range(N_step),desc="make_fig",total=N_step):
        fig = plt.figure(figsize=(20,20))
        ax = fig.add_subplot(111,projection="3d")
        ax.axis("off")
        # ax.view_init(45,45)
        ax.view_init(elev=view[0], azim=view[1], roll=view[2])
        mask = prediction[0,:,0] <= i * dt
        x, y, z = pos[0,...,0], pos[0,...,1], pos[0,...,2]
        x_m, y_m, z_m = x[mask], y[mask], z[mask]
        g_x, g_y, g_z = gate_pos[...,0], gate_pos[...,1], gate_pos[...,2]
        vmin = np.percentile(prediction, 1)
        vmax = np.percentile(prediction, 99)

        # cmap = mpl.cm.plasma
        cmap = mpl.cm.turbo
        norm = mpl.colors.Normalize(vmin=vmin,vmax=vmax)
        color_mapper = mpl.cm.ScalarMappable(norm = norm, cmap = cmap)

        sc1 = ax.scatter(
            x_m, y_m, z_m, 
            c= color_mapper.to_rgba(prediction[0,mask,0]),
            s = 3
        )

        sc1 = ax.scatter(
            g_x, g_y, g_z, 
            c = 'black',
            s= 200,
            marker='d',
            alpha=.7,
            ec='black',
            lw=2
        )
        x_min, x_max = np.min(x), np.max(x)
        y_min, y_max = np.min(y), np.max(y)
        z_min, z_max = np.min(z), np.max(z)

        ax.set_xlim((x_min, x_max))
        ax.set_ylim((y_min, y_max))
        ax.set_zlim((z_min, z_max))

        ax.set_aspect("equal")
        fig_ls.append(fig)
        plt.close()

    return fig_ls
# %% ----------------------------------------
def save_figs(
    figs: List[Figure],
    dir: str
) -> None:
    
    for i,f in enumerate(figs):
        f.savefig(f"{dir}/{i:02d}.png")
# %% ----------------------------------------
def save_filltime_solo_gif(save_path:str,
                prediction: ijt.Array[float, ijt.Shape["node_idx 1"]],
                pos:ijt.Array[float,ijt.Shape['node_idx, xyz']],
                gate_pos:ijt.Array[float,ijt.Shape['n_gates, xyz']] = None,
                dt: float = 0.1,
                view: tuple = (90,0,90),
                duration:int=500):

    max_t = np.max(prediction)
    N_step = int(max_t // dt) + 1

    # vmin, vmax = np.percentile(prediction, [1, 99])
    vmin, vmax = np.min(prediction), np.max(prediction)
    cmap = mpl.cm.turbo
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)

    xyz_min = np.min(pos,axis=0)
    xyz_max = np.max(pos,axis=0)

    # Create a single figure & scatter
    fig = plt.figure(figsize=(20, 20))
    ax = fig.add_subplot(111, projection="3d")
    ax.axis("off")
    ax.view_init(elev=view[0], azim=view[1], roll=view[2])
    ax.set_xlim((xyz_min[0], xyz_max[0]))
    ax.set_ylim((xyz_min[1], xyz_max[1]))
    ax.set_zlim((xyz_min[2], xyz_max[2]))
    ax.set_aspect("equal")

    # Initial scatter (empty)
    ## Gate figure
    if gate_pos is not None:
        z_offset = np.full_like(gate_pos[:,2], fill_value=np.max(gate_pos[:,2]))
        ax.scatter(
                    gate_pos[:, 0], gate_pos[:, 1], z_offset,
                    c='black', s=200, marker='d', alpha=.7, ec='black', lw=2
                )

    ## Initial (time==0) plot
    mask = (prediction[:, 0] <= dt)
    # colors_rgba = sm.to_rgba(prediction[0, mask, 0])
    pos_sub = pos[mask]
    sc_node = ax.scatter(
                pos_sub[:, 0], pos_sub[:, 1], pos_sub[:, 2],
                c=prediction[mask,0],
                marker='o',
                cmap=cmap,
                norm=norm
            )
    
    cbar = fig.colorbar(sm,ax=ax,orientation='horizontal', fraction=0.046, pad=0.04, aspect=10)
    cbar.ax.tick_params(labelsize=23)  # tick label size
    cbar.set_label('Fill Time', fontsize=25)  # label size

    frame_indices = list(range(0, N_step))

    def update(frame_idx_in_list):
        i = frame_indices[frame_idx_in_list] 
            
        current_time = i * dt
        mask = prediction[:, 0] <= current_time

        # Update the data for the scatter plot
        pos_sub = pos[mask]
        sc_node._offsets3d = (pos_sub[:,0], pos_sub[:,1], pos_sub[:,2])
        sc_node.set_array(prediction[mask, 0])

        pbar.update(1)

        return sc_node,

    pbar = tqdm(total=N_step+1, desc="make fig", ncols=60)

    anim = animation.FuncAnimation(
            fig,
            update,
            frames=len(frame_indices), # Total number of frames to pass to update function
            interval=duration,         # Delay between frames in ms
            blit=False,                # Set to True for performance, but can cause issues with 3D plots
            repeat=False               # Don't loop the animation indefinitely in the display
        )

    anim.save(save_path, writer='pillow', fps=1000/duration,dpi=50)
    plt.close(fig)
