# %%
from typing import List, Dict, Any

import pandas as pd
import numpy as np

import plotly.graph_objects as go

from jaxtyping import Float, Array

# %%


class VizualizerBase:

    def __init__(
        self,
        marker: Dict[str, Any] = dict(size=2),
        layout: Dict[str, Any] = dict(scene=dict(aspectmode="data")),
        hovertemplate: str = "x: %{x:.5f}<br>y: %{y:.5f}<br>z: %{z:.5f}<br>",
        line: Dict[str, Any] = dict(color="rgba(125,125,125,0.9)", width=2.0),
        colorscale: str = 'Turbo',
    ):
        """
        Plotly Scatter3d arguments.
        """
        # Default Plotly 3D setting
        self.marker = marker
        self.layout = layout
        self.hovertemplate = hovertemplate
        self.line = line
        self.colorscale=colorscale

    def append_two_figs(self, fig1: go.Figure, fig2: go.Figure) -> go.Figure:

        fig_appended = go.Figure(fig1.data + fig2.data, layout=self.layout)

        return fig_appended
    

    def plot_position(self, position: np.ndarray,
                    name:str = None) -> go.Figure:

        if name is None:
            name = 'Position'

        sc = go.Scatter3d(
            x=position[:, 0],
            y=position[:, 1],
            z=position[:, 2],
            mode="markers",
            marker=self.marker,
            hovertemplate=self.hovertemplate,
            name=name,
        )

        return go.Figure(sc, layout=self.layout)

    def plot_values(
        self,
        position: np.ndarray,  # (N,3)
        value: np.ndarray,  # (N,)
        name: str = None,
        cmin: float = None,
        cmax: float = None,
    ) -> go.Figure:

        value = value.flatten()

        marker = dict(
            size=self.marker["size"],
            color=value,
            colorscale=self.colorscale,
            colorbar=dict(thickness=20, orientation="h"),
            cmin=cmin,
            cmax=cmax,
        )

        hovertemplate = self.hovertemplate + "<br>%{customdata:.3f}"

        sc = go.Scatter3d(
            x=position[:, 0],
            y=position[:, 1],
            z=position[:, 2],
            mode="markers",
            marker=marker,
            name=name,
            showlegend=True,
            hovertemplate=hovertemplate,
            customdata=value,
        )

        return go.Figure(sc, layout=self.layout)

    def plot_edges(
        self,
        senders: np.ndarray,
        receivers: np.ndarray,
        position: np.ndarray = None,
        position_r: np.ndarray = None,
        position_s: np.ndarray = None,
        color: np.ndarray = None,
        show_direction: bool = False,
    ) -> go.Figure:

        if position_s is None and position_r is None:
            return self.plot_edges(
                senders=senders,
                receivers=receivers,
                position_r=position,
                position_s=position,
                color=color,
                show_direction=show_direction,
            )

        edges_coord = np.stack(
            [position_r[receivers, :], position_s[senders, :]], axis=1
        )
        # Plotting purpose
        xe = list()
        ye = list()
        ze = list()

        for i, e in enumerate(edges_coord):
            xe += e[..., 0].flatten().tolist() + [
                None,
            ]
            ye += e[..., 1].flatten().tolist() + [
                None,
            ]
            ze += e[..., 2].flatten().tolist() + [
                None,
            ]

        line = self.line

        # Coloring option for edges
        add_color = not (color is None)
        if add_color:
            assert len(color) == len(
                senders
            ), "color vector must have the same first dimension with senders/receivers"
            color_lines = list()

            for i in range(len(edges_coord)):
                color_lines += [color[i], color[i]]

            line["color"] = color_lines
            line["colorscale"] = "Viridis"

        edge_plot = go.Scatter3d(
            x=xe,
            y=ye,
            z=ze,
            mode="lines",
            line=line,  # self.line,
            showlegend=True,
            name="Edges",
            hoverinfo="skip",
        )

        fig = go.Figure(edge_plot, layout=self.layout)

        if show_direction:
            for p in np.stack((senders, receivers), axis=-1):
                fig.add_trace(
                    go.Cone(
                        x=[position_r[p[1], 0]],
                        y=[position_r[p[1], 1]],
                        z=[position_r[p[1], 2]],
                        u=[position_r[p[1], 0] - position_s[p[0], 0]],
                        v=[position_r[p[1], 1] - position_s[p[0], 1]],
                        w=[position_r[p[1], 2] - position_s[p[0], 2]],
                        showlegend=False,
                        showscale=False,
                        colorscale=[[0, "rgb(255,0,0)"], [1, "rgb(255,0,0)"]],
                    )
                )

        return fig

    def plot_markers(
        self, position: np.ndarray, symbol: str, color: str = "black", size: int = 5, name:str = None
    ):

        marker = dict(
            size=size,
            color=color,
            symbol=symbol,
        )

        sc = go.Scatter3d(
            x=position[:, 0],
            y=position[:, 1],
            z=position[:, 2],
            mode="markers",
            marker=marker,
            name=f"{name}_Valves",
            showlegend=True,
        )

        return go.Figure(sc, layout=self.layout)

    def plot_valves(self, position: np.ndarray, name:str = None):

        return self.plot_markers(
            position=position, symbol="diamond", size=5, color="black", name=name,
        )

    def make_animation(
        self,
        position: Float[Array, "N 3"],
        values: Float[Array, "N ts"],
        ts: List[float],
        valve_pos: Float[Array, "G 3"] = None,
        cmin: float = None,
        cmax: float = None,
    ) -> go.Figure:

        T = len(ts)

        if cmin is None:
            cmin = np.nanmin(values)

        if cmax is None:
            cmax = np.nanmax(values)

        # Global layout settings
        updatemenus = dict(
            type="buttons",
            buttons=[
                dict(
                    label="Play",
                    method="animate",
                    args=[
                        None,
                        dict(
                            frame=dict(redraw=True), fromcurrent=True, mode="immediate"
                        ),
                    ],
                )
            ],
            x=0,
            y=-0.1,
        )

        if not valve_pos is None:
            fig_valve = self.plot_valves(position=valve_pos)

        sliders_dict = dict(
            active=0,
            x=0.1,
            y=0,
            len=0.9,
            currentvalue=dict(prefix="Timstep ", visible=True, xanchor="right"),
            steps=[],
        )

        slider_step = dict(
            args=[[0], dict(frame=dict(redraw=True), mode="immediate")],
            label="{:.4f}".format(ts[0]),
            method="animate",
        )

        # Initialize figure
        fig_init = self.plot_values(
            position=position, value=values[:, 0], cmin=cmin, cmax=cmax
        )

        if not valve_pos is None:
            fig_init = self.append_two_figs(fig_init, fig_valve)

        frame_init = go.Frame(data=fig_init.data[0], name=0)

        sliders_dict["steps"].append(slider_step.copy())

        frames = [frame_init]

        for i in range(1, T):

            fig_t = self.plot_values(
                position=position, value=values[:, i], cmin=cmin, cmax=cmax
            )
            if not valve_pos is None:
                fig_t = self.append_two_figs(fig_t, fig_valve)

            # Update frame
            frame = go.Frame(data=fig_t.data[0], name=ts[i])
            frames.append(frame)

            # Update slider
            slider_step = dict(
                args=[[ts[i]], dict(frame=dict(redraw=True), mode="immediate")],
                label="{:.4f}".format(ts[i]),
                method="animate",
            )

            sliders_dict["steps"].append(slider_step)

        fig = fig_init.update(frames=frames)
        fig = fig.update_layout(updatemenus=[updatemenus], sliders=[sliders_dict])

        return fig

    def plot_deflfection(
        self,
        position: np.ndarray,  # (N,3)
        deflection: np.ndarray,  # (N,3)
        cmin: float = None,
        cmax: float = None,
    ) -> go.Figure:
        
        deflection = deflection.squeeze()

        assert deflection.shape[1] == 3, "Deflction must be expressed in 3D axis (X,Y,Z)"

        if cmin is None:
            cmin = np.min(deflection,axis=0)

        if cmax is None:
            cmax = np.max(deflection,axis=0)

        fig = self.plot_values(position=position,
                                value=deflection[:,0],
                                name='Deflection X',
                                cmin=cmin[0].item(),
                                cmax=cmax[0].item())
    
        fig_y = self.plot_values(position=position,
                            value=deflection[:,1],
                            name='Deflfection Y',
                            cmin=cmin[1].item(),
                            cmax=cmax[1].item())
        
        fig = self.append_two_figs(fig,fig_y)

        fig_z = self.plot_values(position=position,
                            value=deflection[:,2],
                            name='Deflfection Z',
                            cmin=cmin[2].item(),
                            cmax=cmax[2].item())
        
        fig = self.append_two_figs(fig,fig_z)


        return fig


