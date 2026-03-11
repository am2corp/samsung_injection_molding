#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

#%%
class FeatNodeGateInput(tp.NamedTuple):

    node_coordinates: Array[float,Shape['n_node, xyz']]
    gates_coordinates: Array[float,Shape['n_gate, xyz']]

#%%
class FeatNode2Gate(tp.NamedTuple):

    node2gate_vector: Array[float, Shape['n_node, n_gate, xyz']]
    node2gate_idx: Array[int, Shape['n_node']]

    @classmethod
    def from_array(cls,
                    node_coordinates: Array[float,Shape['n_node, xyz']],
                    gates_coordinates: Array[float,Shape['n_gate, xyz']]
                    ) -> "FeatNode2Gate":
        
        return cls.from_featdata(FeatNodeGateInput(node_coordinates=node_coordinates,
                                                    gates_coordinates=gates_coordinates))

    @classmethod
    def from_featdata(cls, feat_data: FeatNodeGateInput) -> "FeatNode2Gate":

        node_coordinates = feat_data.node_coordinates
        gates_coordinates = feat_data.gates_coordinates


        node2gate_vector = gates_coordinates[None,:] - node_coordinates[:,None]
        node2gate_dist = np.linalg.norm(node2gate_vector,axis=-1)       

        node2gate_idx = np.argmin(node2gate_dist,axis=-1)

        return cls(
            node2gate_vector = node2gate_vector,
            node2gate_idx = node2gate_idx
        )