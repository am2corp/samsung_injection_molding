# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import SendersReceivers


# %%
class FeatNodeValveDist2DInput(tp.NamedTuple):

    node_coordinates: Array[float, Shape["n_node, xyz"]]
    valve_gate_coordinates: tp.List[Array[float, Shape["n_gates, xyz"]]]


# %%
class FeatNodeValveDist2D(tp.NamedTuple):

    node2valve_dist: Array[float, Shape["n_node"]]

    @classmethod
    def from_array(
        cls,
        node_coordinates: Array[float, Shape["n_node, xyz"]],
        valve_gate_coordinates: tp.List[Array[float, Shape["n_gates, xyz"]]],
    ) -> "FeatNodeValveDist2D":

        return cls.from_rawdata(
            FeatNodeValveDist2DInput(
                node_coordinates=node_coordinates,
                valve_gate_coordinates=valve_gate_coordinates,
            )
        )

    @classmethod
    def from_rawdata(cls, feat_data: FeatNodeValveDist2DInput) -> "FeatNodeValveDist2D":

        node2valve_dist = list()

        for gates in feat_data.valve_gate_coordinates:

            node2gate_dist = np.linalg.norm(
                gates[None] - feat_data.node_coordinates[:, None],
                axis=-1,
            )  # (n_node,n_gates)
            node2_gate_min_dst = np.min(node2gate_dist, axis=-1)

            node2valve_dist.append(node2_gate_min_dst)

        node2valve_dist = np.stack(node2valve_dist, axis=1)

        return cls(node2valve_dist=node2valve_dist)
