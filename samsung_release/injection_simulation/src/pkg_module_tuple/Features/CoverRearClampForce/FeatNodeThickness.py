#%%
import typing as tp

import numpy as np
from scipy.spatial import KDTree

from injection_simulation.src.pkg_module_tuple import Array, Shape

#%%

class FeatNodeThicknessInput(tp.NamedTuple):

    node_coordinates: Array[float, Shape['n_node, xyz']]
    element_normal: Array[float, Shape['n_element, xyz']]
    element_index: Array[int, Shape['n_element, 3']]

class FeatNodeThickness(tp.NamedTuple):
    """
    Represents the thickness calculated for elements on one of the surfaces.
    """
    node_thickness: Array[float, Shape['n_element_s1']]
    node_index_s1: Array[int, Shape['n_element_s1']] # Node representing the upside dual domain
    node_index_s2: Array[int, Shape['n_element_s2']] # Node representing the downside dual domain

    @classmethod
    def from_array(cls,
                    node_coordinates: Array[float, Shape['n_node, xyz']],
                    element_normal: Array[float, Shape['n_element, xyz']],
                    element_index: Array[int, Shape['n_element, 3']]
                    ) -> "FeatNodeThickness":
    
        return cls.from_featdata(feat_data=FeatNodeThicknessInput(
                                    node_coordinates=node_coordinates,
                                    element_normal=element_normal,
                                    element_index=element_index))

    @classmethod
    def from_featdata(cls, feat_data: FeatNodeThicknessInput) -> "FeatNodeThickness":

        normal_axis = 2

        element_normal = feat_data.element_normal
        node_coordinates = feat_data.node_coordinates
        element_index = feat_data.element_index

        node_index_s1 = np.unique(element_index[element_normal[:, normal_axis] > 0])
        node_index_s2 = np.unique(element_index[element_normal[:, normal_axis] <= 0])

        if len(node_index_s1) == 0 or len(node_index_s1) == 0:
            raise ValueError(f"Could not separate elements into two distinct surfaces based on normal vectors along axis {normal_axis}.")

        node_coord_s1 = node_coordinates[node_index_s1]
        node_coord_s2 = node_coordinates[node_index_s2]

        kdt = KDTree(data=node_coord_s2[...,:2])
        _, nearest_id = kdt.query(x=node_coord_s1[...,:2])

        thickness = node_coord_s1[...,-1] - node_coord_s2[nearest_id,-1]

        thickness = np.maximum(thickness,0) 

        return cls(
            node_thickness=thickness,
            node_index_s1=node_index_s1,
            node_index_s2=node_index_s2,
        )
