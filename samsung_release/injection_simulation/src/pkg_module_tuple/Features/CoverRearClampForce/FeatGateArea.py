#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

#%%
class FeatGateAreaInput(tp.NamedTuple):

    element_area: Array[float, Shape['n_element, 1']]
    element_coordinates: Array[float,Shape['n_element, 3, xyz']]
    gate_coordinates: Array[float, Shape['n_gates , xyz']]

#%%
class FeatGateArea(tp.NamedTuple):
    """Compute the area covered by each gate.
        Element - Gate closeness is computed in 2d.
    """

    area: Array[float,Shape['n_gates, 1']]

    @classmethod
    def from_array(cls,
                    element_area: Array[float, Shape['n_element, 1']],
                    element_coordinates: Array[float,Shape['n_element, 3, xyz']],
                    gate_coordinates: Array[float, Shape['n_gates , xyz']]) -> "FeatGateArea":
    
        return cls.from_featdata(feat_data=FeatGateAreaInput(element_area=element_area,
                                                            element_coordinates=element_coordinates,
                                                            gate_coordinates=gate_coordinates))

    @classmethod
    def from_featdata(cls, feat_data: FeatGateAreaInput) -> "FeatGateArea":

        element_center_coord = np.mean(feat_data.element_coordinates,axis=1)[:,:2]       
        gate_coordinates = feat_data.gate_coordinates[:,:2]

        _dist_gate2element = np.linalg.norm(element_center_coord[:,None] - gate_coordinates[None], axis=-1)
        _closest_id = np.argmin(_dist_gate2element,axis=1)

        gate_area = snp.segment_sum(data=feat_data.element_area,
                        segment_ids=_closest_id,
                        num_segments=len(gate_coordinates))

        return cls(
            area=gate_area
        )
    