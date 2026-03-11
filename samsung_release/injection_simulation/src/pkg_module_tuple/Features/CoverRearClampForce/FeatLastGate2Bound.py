#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

#%%
class FeatLastGate2BoundInput(tp.NamedTuple):

    node_coordinates: Array[float,Shape['n_nodes, xyz']]
    node2gate_idx: Array[int,Shape['n_nodes']]
    gates_coordinates: Array[float,Shape['n_gates, xy']]
    gates_times: Array[float,Shape['n_ts, n_gates, open/close=2']]

#%%
class FeatLastGate2Bound(tp.NamedTuple):

    last_gates_dist2bound: Array[float,Shape['n_gates, bound_direction=3']]

    @classmethod
    def from_array(
        cls,
        node_coordinates: Array[float,Shape['n_nodes, xyz']],
        node2gate_idx: Array[int,Shape['n_nodes']],
        gates_coordinates: Array[float,Shape['n_gates, xy']],
        gates_times: Array[float,Shape['n_ts, n_gates, open/close=2']],
    ) -> "FeatLastGate2Bound":
        
        return cls.from_featdata(
            FeatLastGate2BoundInput(
                node_coordinates=node_coordinates,
                node2gate_idx=node2gate_idx,
                gates_coordinates=gates_coordinates,
                gates_times=gates_times
            )
        )

    @classmethod
    def from_featdata(cls, feat_data: FeatLastGate2BoundInput) -> "FeatLastGate2Bound":

        node_coord = feat_data.node_coordinates
        n2g_idx = feat_data.node2gate_idx
        gates_coord = feat_data.gates_coordinates
        gates_open_time = feat_data.gates_times[-1,:,0]

        _last_open_time = np.max(gates_open_time)
        _last_gates_mask = (gates_open_time == _last_open_time)

        gate_x_right = snp.segment_max(data=node_coord[:,0],
                segment_ids=n2g_idx,
                num_segments=len(gates_coord))

        gate_x_left = snp.segment_min(data=node_coord[:,0],
                        segment_ids=n2g_idx,
                        num_segments=len(gates_coord))

        gate_y_bot = snp.segment_min(data=node_coord[:,1],
                        segment_ids=n2g_idx,
                        num_segments=len(gates_coord))

        gate_y_top = snp.segment_max(data=node_coord[:,1],
                        segment_ids=n2g_idx,
                        num_segments=len(gates_coord))

        x2bound = np.where(gates_coord[:,0]<0,gate_x_left,gate_x_right)

        last_gates_x2bound = np.abs(gates_coord[:,0] - x2bound) * _last_gates_mask
        last_gates_ytop = np.abs(gates_coord[:,1] - gate_y_top) * _last_gates_mask
        last_gates_ybot = np.abs(gates_coord[:,1] - gate_y_bot) * _last_gates_mask

        last_gates_dist2bound = np.stack([last_gates_x2bound,last_gates_ytop,last_gates_ybot],axis=1)

        return cls(
            last_gates_dist2bound = last_gates_dist2bound
        )